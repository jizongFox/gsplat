"""Per-pixel depth planes of RaDe-GS (Zhang et al., arXiv 2406.01467v2).

With ``depth_model="rade"`` the depth of a primitive varies over its footprint
along a plane instead of being the z of its centre. As in the official code
(HKUST-SAIL/RaDe-GS, ``render_forward.cu``), the plane is the tangent plane at
the centre of the surface where each camera ray meets the density maximum of a
3D Gaussian; its normal is ``-normalize(Sigma_cam^-1 mu_cam)``. A 2D Gaussian
(surfel) uses its own plane. In normalised image coordinates
``x' = (u - cx) / fx``, ``y' = (v - cy) / fy``, the ray distance ``t`` of the
plane is linearised at the centre ``(x'_c, y'_c) = (mu_x, mu_y) / mu_z``::

    t(x', y') ~= l + q_x (x' - x'_c) + q_y (y' - y'_c),    l = |mu_cam|
    q_x = x'_c mu_z^2 / l - l m_x / (m . (x'_c, y'_c, 1)), m = +-normal, m . mu > 0

and the depth is ``z = t / |(x', y', 1)|`` per pixel. The official code applies
the same per-pixel cosine; paper v2 Eq. 15 uses the cosine at the centre.

``t`` is affine in ``(x', y')``, so its alpha blend is exact through colour
channels: ``sum_i w_i t_i = A + x' Q_x + y' Q_y``, where ``A, Q_x, Q_y`` are the
blended per-primitive ``(a, q_x, q_y)`` with ``a = l - q_x x'_c - q_y y'_c``.
The median depth evaluates the plane of the primitive that brings the
accumulated opacity over 0.5.
"""

from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .cuda._torch_impl import _quat_to_rotmat

# lower bound of m . (x'_c, y'_c, 1) (unit m), as in the official code
_MIN_DOT = 1e-7
# near-zero or negative camera z of culled primitives: keeps their (unused)
# planes finite so that zero gradients stay zero
_MIN_Z = 1e-6


def rade_normals(
    means: Tensor,  # [N, 3]
    quats: Tensor,  # [N, 4]
    scales: Tensor,  # [N, 3]
    viewmats: Tensor,  # [C, 4, 4]
) -> Tensor:
    """Camera-space RaDe normals of 3D Gaussians, facing the camera.

    ``-normalize(Sigma_cam^-1 mu_cam)``: the normal at the centre of the surface
    of ray-wise density maxima. For a flat Gaussian it is the shortest axis.

    Returns:
        Unit normals in each camera frame. [C, N, 3]
    """
    return _normals(means, quats, scales, viewmats[:, None])


def gaussian_depth_planes(
    means: Tensor,  # [..., 3]
    quats: Tensor,  # [..., 4]
    scales: Tensor,  # [..., 3]
    viewmats: Tensor,  # [..., 4, 4]
) -> Tensor:
    """Depth planes ``(a, q_x, q_y)`` of 3D Gaussians in cameras. [..., 3]

    The leading dimensions broadcast: ``viewmats[:, None]`` with [N] Gaussians
    gives [C, N]; gathered camera-Gaussian pairs give [nnz].
    """
    return depth_planes(
        camera_means(means, viewmats), _normals(means, quats, scales, viewmats)
    )


def camera_means(
    means: Tensor,  # [..., 3]
    viewmats: Tensor,  # [..., 4, 4]
) -> Tensor:
    """Camera-space centres (leading dimensions broadcast). [..., 3]"""
    return (viewmats[..., :3, :3] @ means[..., None])[..., 0] + viewmats[..., :3, 3]


def _normals(means, quats, scales, viewmats):
    """`rade_normals` with broadcasting leading dimensions."""
    R = _quat_to_rotmat(quats)  # [..., 3, 3]
    # Sigma^-1 = R diag(1 / s^2) R^T; only the direction of Sigma^-1 mu is used,
    # so the scales are normalised by the smallest one. Not detached: its ratio
    # to itself is 1 with a zero gradient, while a constant would give the
    # shortest axis of a flat Gaussian a gradient of -2 / s_min that cancels.
    inv_sq = (scales.min(dim=-1, keepdim=True).values / scales) ** 2
    rot = viewmats[..., :3, :3]
    centres = -(rot.transpose(-1, -2) @ viewmats[..., :3, 3:])[..., 0]
    rel = means - centres  # world frame
    local = (R.transpose(-1, -2) @ rel[..., None])[..., 0] * inv_sq
    world = (R @ local[..., None])[..., 0]  # Sigma^-1 (mu - centre)
    m = (rot @ world[..., None])[..., 0]  # Sigma_cam^-1 mu_cam
    return -F.normalize(m, dim=-1)


def depth_planes(
    means_cam: Tensor,  # [..., 3]
    normals: Tensor,  # [..., 3]
) -> Tensor:
    """Per-primitive ray-distance planes ``(a, q_x, q_y)``. [..., 3]

    ``means_cam`` are the camera-space centres and ``normals`` the camera-space
    plane normals (either orientation).
    """
    z = means_cam[..., 2].clamp(min=_MIN_Z)
    xc = means_cam[..., 0] / z
    yc = means_cam[..., 1] / z
    dist = torch.linalg.norm(means_cam, dim=-1).clamp(min=_MIN_Z)
    # orient m away from the camera: m . mu > 0
    m = torch.where((normals * means_cam).sum(-1, keepdim=True) < 0, -normals, normals)
    dot = (m[..., 0] * xc + m[..., 1] * yc + m[..., 2]).clamp(min=_MIN_DOT)
    qx = xc * z * z / dist - dist * m[..., 0] / dot
    qy = yc * z * z / dist - dist * m[..., 1] / dot
    a = dist - qx * xc - qy * yc
    return torch.stack([a, qx, qy], dim=-1)


def _ray_coords(
    Ks: Tensor, width: int, height: int  # [C, 3, 3]
) -> Tuple[Tensor, Tensor, Tensor]:
    """Normalised coordinates of the pixel centres and the ray cosine.

    Pixel centres are at ``(u + 0.5, v + 0.5)`` as in the rasterizer.
    Returns x' [C, 1, W, 1], y' [C, H, 1, 1] and cos [C, H, W, 1].
    """
    u = torch.arange(width, device=Ks.device, dtype=Ks.dtype) + 0.5
    v = torch.arange(height, device=Ks.device, dtype=Ks.dtype) + 0.5
    fx, fy = Ks[:, 0, 0, None], Ks[:, 1, 1, None]
    cx, cy = Ks[:, 0, 2, None], Ks[:, 1, 2, None]
    x = ((u[None] - cx) / fx)[:, None, :, None]
    y = ((v[None] - cy) / fy)[:, :, None, None]
    cos = torch.rsqrt(1.0 + x * x + y * y)
    return x, y, cos


def plane_depth(
    render_planes: Tensor,  # [C, H, W, 3]
    Ks: Tensor,  # [C, 3, 3]
) -> Tensor:
    """Blended camera z from the blended planes ``(A, Q_x, Q_y)``. [C, H, W, 1]

    Like the blended centre z of ``render_mode="D"``, it is not normalised by
    the alpha.
    """
    height, width = render_planes.shape[1:3]
    x, y, cos = _ray_coords(Ks, width, height)
    a, qx, qy = render_planes.split(1, dim=-1)
    return (a + x * qx + y * qy) * cos


def median_plane_depth(
    planes: Tensor,  # [C, N, 3] or [nnz, 3]
    flatten_ids: Tensor,  # [n_isects]
    median_ids: Tensor,  # [C, H, W]
    render_alphas: Tensor,  # [C, H, W, 1]
    Ks: Tensor,  # [C, 3, 3]
) -> Tensor:
    """Camera z of the median primitive's plane at each pixel. [C, H, W, 1]

    0 where no primitive is blended, as the 2DGS median depth.
    """
    height, width = median_ids.shape[1:3]
    if flatten_ids.numel() == 0:
        return render_alphas.new_zeros(render_alphas.shape)
    x, y, cos = _ray_coords(Ks, width, height)
    gaussian = flatten_ids[median_ids.long()]  # [C, H, W]
    a, qx, qy = planes.reshape(-1, 3)[gaussian].split(1, dim=-1)
    depth = (a + x * qx + y * qy) * cos
    return torch.where(render_alphas > 0, depth, torch.zeros_like(depth))
