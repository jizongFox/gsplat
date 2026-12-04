"""RaDe-GS depth planes (arXiv 2406.01467v2), `depth_model="rade"`.

- The plane math matches the exact tangent plane and a transcription of the
  official code (HKUST-SAIL/RaDe-GS, render_forward.cu computeCov2D).
- `rasterization` matches a per-pixel PyTorch reference that blends the plane
  depth of every Gaussian at every pixel, in values and gradients.
- The median ids of the 3DGS forward kernels agree and leave the images alone.
- `rasterization_2dgs` keeps its distortion and colours, and its plane depth
  follows the exact ray-surfel intersection near the surfel centre.
"""

import math
import os

import pytest
import torch
import torch.nn.functional as F

from gsplat.rade import depth_planes, rade_normals

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _random_gaussians(n, *, dtype=torch.float32, device="cpu", flat=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.rand(n, 3, generator=g, dtype=dtype) * 2.0 - 1.0
    means[:, 2] = means[:, 2] * 0.8 + 3.0
    quats = torch.randn(n, 4, generator=g, dtype=dtype)
    scales = torch.rand(n, 3, generator=g, dtype=dtype) * 0.15 + 0.05
    if flat:
        scales[:, 2] = 1e-5
    return means.to(device), quats.to(device), scales.to(device)


def _camera(*, dtype=torch.float32, device="cpu", width=48, height=40):
    angle = 0.3
    rot = torch.tensor(
        [
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ],
        dtype=dtype,
    )
    viewmat = torch.eye(4, dtype=dtype)
    viewmat[:3, :3] = rot
    viewmat[:3, 3] = torch.tensor([0.2, -0.1, 0.3], dtype=dtype)
    K = torch.tensor(
        [[40.0, 0.0, width / 2 + 1.3], [0.0, 42.0, height / 2 - 0.7], [0.0, 0.0, 1.0]],
        dtype=dtype,
    )
    return viewmat[None].to(device), K[None].to(device), width, height


def _cam_means(means, viewmats):
    return (
        torch.einsum("cij,nj->cni", viewmats[:, :3, :3], means)
        + viewmats[:, None, :3, 3]
    )


def test_depth_planes_are_the_tangent_planes():
    """At the centre, t and its slope equal the exact plane's ray distance."""
    g = torch.Generator().manual_seed(1)
    mu = torch.rand(64, 3, generator=g, dtype=torch.float64) - 0.5
    mu[:, 2] += 3.0
    n = F.normalize(torch.randn(64, 3, generator=g, dtype=torch.float64), dim=-1)
    planes = depth_planes(mu, n)
    xc, yc = mu[:, 0] / mu[:, 2], mu[:, 1] / mu[:, 2]
    ray = torch.stack([xc, yc, torch.ones_like(xc)], dim=-1).requires_grad_(True)
    # exact ray distance to the plane through mu with normal n
    t = (n * mu).sum(-1) * ray.norm(dim=-1) / (n * ray).sum(-1)
    (slope,) = torch.autograd.grad(t.sum(), ray)
    a, qx, qy = planes.unbind(-1)
    torch.testing.assert_close(a + qx * xc + qy * yc, mu.norm(dim=-1))
    torch.testing.assert_close(qx, slope[:, 0])
    torch.testing.assert_close(qy, slope[:, 1])


def test_rade_matches_official_code():
    """Normals and planes against a transcription of the official computeCov2D."""
    means, quats, scales = _random_gaussians(32, dtype=torch.float64)
    viewmats, Ks, _, _ = _camera(dtype=torch.float64)
    normals = rade_normals(means, quats, scales, viewmats)[0]
    planes = depth_planes(_cam_means(means, viewmats)[0], normals)

    from gsplat.cuda._torch_impl import _quat_to_rotmat

    R = _quat_to_rotmat(quats)
    W = viewmats[0, :3, :3]
    fx, fy = Ks[0, 0, 0], Ks[0, 1, 1]
    for i in range(len(means)):
        t = W @ means[i] + viewmats[0, :3, 3]
        cov = R[i] @ torch.diag(scales[i] ** 2) @ R[i].T
        cov_cam_inv = torch.linalg.inv(W @ cov @ W.T)
        u, v = t[0] / t[2], t[1] / t[2]
        uvh = torch.stack([u, v, torch.ones_like(u)])
        uvh_mn = F.normalize(cov_cam_inv @ uvh, dim=0)
        vbn = uvh_mn @ uvh
        l = t.norm()
        # glm::mat3(...) takes columns
        nJ_inv = torch.stack(
            [
                torch.stack([v * v + 1, -u * v, torch.zeros_like(u)]),
                torch.stack([-u * v, u * u + 1, torch.zeros_like(u)]),
                torch.stack([-u, -v, torch.zeros_like(u)]),
            ],
            dim=1,
        )
        factor_normal = l / (u * u + v * v + 1)
        plane = nJ_inv @ (uvh_mn / vbn)
        # official: t = ray_plane.x * (u_c - u) + ... + l, with
        # ray_plane.x = plane[0] * factor_normal / fx
        ray_plane = plane[:2] * factor_normal / torch.stack([fx, fy])
        torch.testing.assert_close(planes[i, 1] / fx, -ray_plane[0])
        torch.testing.assert_close(planes[i, 2] / fy, -ray_plane[1])
        nJ = torch.stack(
            [
                torch.stack([1 / t[2], torch.zeros_like(u), -t[0] / t[2] ** 2]),
                torch.stack([torch.zeros_like(u), 1 / t[2], -t[1] / t[2] ** 2]),
                t / l,
            ],
            dim=1,
        )
        ray_normal = torch.stack(
            [-plane[0] * factor_normal, -plane[1] * factor_normal, -torch.ones_like(u)]
        )
        torch.testing.assert_close(normals[i], F.normalize(nJ @ ray_normal, dim=0))


def test_flat_gaussian_normal_is_its_shortest_axis():
    means, quats, scales = _random_gaussians(16, flat=True)
    viewmats, _, _, _ = _camera()
    from gsplat.cuda._torch_impl import _quat_to_rotmat

    axis = torch.einsum(
        "ij,nj->ni", viewmats[0, :3, :3], _quat_to_rotmat(quats)[:, :, 2]
    )
    normals = rade_normals(means, quats, scales, viewmats)[0]
    torch.testing.assert_close(
        (normals * axis).sum(-1).abs(), torch.ones(16), atol=1e-5, rtol=0
    )
    # facing the camera
    assert ((normals * _cam_means(means, viewmats)[0]).sum(-1) < 0).all()


def _reference_3dgs(meta, planes, Ks, width, height):
    """Per-pixel blend of every Gaussian's plane depth, in the kernel's order.

    Returns the expected depth, the alpha and the median depth, [C, H, W, 1].
    """
    means2d, conics, opac = meta["means2d"], meta["conics"], meta["opacities"]
    offsets, flatten_ids = meta["isect_offsets"], meta["flatten_ids"]
    C = offsets.shape[0]
    tile = meta["tile_size"]
    # flatten_ids index [C * N] or [nnz]
    means2d, conics = means2d.reshape(-1, 2), conics.reshape(-1, 3)
    opac, planes = opac.reshape(-1), planes.reshape(-1, 3)
    ends = torch.cat([offsets.flatten()[1:], offsets.new_tensor([len(flatten_ids)])])
    rows = []
    for c in range(C):
        fx, fy, cx, cy = Ks[c, 0, 0], Ks[c, 1, 1], Ks[c, 0, 2], Ks[c, 1, 2]
        for ty in range(offsets.shape[1]):
            for tx in range(offsets.shape[2]):
                k = (c * offsets.shape[1] + ty) * offsets.shape[2] + tx
                ids = flatten_ids[offsets.flatten()[k] : ends[k]].long()
                ys, xs = torch.meshgrid(
                    torch.arange(ty * tile, min((ty + 1) * tile, height)),
                    torch.arange(tx * tile, min((tx + 1) * tile, width)),
                    indexing="ij",
                )
                ys, xs = ys.flatten().to(Ks.device), xs.flatten().to(Ks.device)
                px, py = xs + 0.5, ys + 0.5
                if len(ids) == 0:
                    continue
                d = means2d[ids][None] - torch.stack([px, py], -1)[:, None]
                co = conics[ids][None]
                sigma = (
                    0.5 * (co[..., 0] * d[..., 0] ** 2 + co[..., 2] * d[..., 1] ** 2)
                    + co[..., 1] * d[..., 0] * d[..., 1]
                )
                alpha = torch.clamp(opac[ids][None] * torch.exp(-sigma), max=0.999)
                valid = (sigma >= 0) & (alpha >= 1.0 / 255.0)
                alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
                t_after = torch.cumprod(1 - alpha, dim=1)
                t_before = torch.cat(
                    [torch.ones_like(alpha[:, :1]), t_after[:, :-1]], 1
                )
                stop = valid & (t_after <= 1e-4)
                stopped = torch.cumsum(stop.int(), dim=1) > 0
                keep = valid & ~stopped
                w = torch.where(keep, alpha * t_before, torch.zeros_like(alpha))
                xn, yn = (px - cx) / fx, (py - cy) / fy
                p = planes[ids][None]
                t = p[..., 0] + xn[:, None] * p[..., 1] + yn[:, None] * p[..., 2]
                cos = torch.rsqrt(1 + xn * xn + yn * yn)
                acc = (w * t).sum(1) * cos
                a = 1 - torch.where(keep, 1 - alpha, torch.ones_like(alpha)).prod(1)
                before = keep & (t_before > 0.5)
                last = torch.where(
                    before, torch.arange(len(ids), device=Ks.device)[None], -1
                ).amax(1)
                med = t.gather(1, last.clamp(min=0)[:, None])[:, 0] * cos
                med = torch.where(last >= 0, med, torch.zeros_like(med))
                rows.append(((c * height + ys) * width + xs, acc, a, med))
    index = torch.cat([r[0] for r in rows])
    values = torch.cat([torch.stack(r[1:], -1) for r in rows])
    out = (
        torch.zeros(C * height * width, 3, device=Ks.device)
        .index_put((index,), values)
        .reshape(C, height, width, 3)
    )
    expected = out[..., 0:1] / out[..., 1:2].clamp(min=1e-10)
    return expected, out[..., 1:2], out[..., 2:3]


@cuda
@pytest.mark.parametrize("forward", ["pixel", "subtile"])
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_rasterization_rade_matches_reference(forward, flat, packed):
    from gsplat import rasterization

    device = torch.device("cuda:0")
    means, quats, scales = _random_gaussians(60, device=device, flat=flat, seed=3)
    viewmats, Ks, width, height = _camera(device=device)
    opacities = torch.rand(60, device=device) * 0.9 + 0.05
    colors = torch.rand(60, 3, device=device)
    leaves = [means, quats, scales, opacities]
    for x in leaves:
        x.requires_grad_(True)

    render, alphas, meta = rasterization(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width,
        height,
        packed=packed,
        render_mode="RGB+ED",
        rasterize_forward=forward,
        depth_model="rade",
    )
    assert render.shape == (1, height, width, 4)
    means_cam = _cam_means(means, viewmats)
    planes = depth_planes(means_cam, rade_normals(means, quats, scales, viewmats))
    if packed:
        planes = planes[meta["camera_ids"], meta["gaussian_ids"]]
    expected, ref_alpha, ref_median = _reference_3dgs(meta, planes, Ks, width, height)

    torch.testing.assert_close(alphas, ref_alpha, atol=1e-4, rtol=0)
    covered = alphas > 0.05
    assert covered.float().mean() > 0.3
    torch.testing.assert_close(
        render[..., 3:][covered], expected[covered], atol=2e-3, rtol=1e-3
    )
    torch.testing.assert_close(meta["render_median"], ref_median, atol=1e-4, rtol=1e-4)
    # the plane depth varies over a Gaussian, the centre z does not
    _, _, meta_c = rasterization(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width,
        height,
        packed=packed,
        render_mode="RGB+ED",
        rasterize_forward=forward,
    )
    assert "render_median" not in meta_c

    weights = torch.randn_like(expected)
    loss = (render[..., 3:] * weights * covered).sum() + (
        meta["render_median"] * weights
    ).sum()
    # the reference shares the projection with the render
    grads = torch.autograd.grad(loss, leaves, retain_graph=True)
    ref_loss = (expected * weights * covered).sum() + (ref_median * weights).sum()
    ref_grads = torch.autograd.grad(ref_loss, leaves)
    for grad, ref in zip(grads, ref_grads):
        scale = ref.abs().max().clamp(min=1e-6)
        torch.testing.assert_close(grad / scale, ref / scale, atol=2e-3, rtol=0)


@cuda
def test_rasterization_2dgs_rade_culled_surfels_keep_gradients_finite():
    """Culled surfels have uninitialised projection normals (NaN here)."""
    from gsplat import rasterization_2dgs

    device = torch.device("cuda:0")
    means, quats, scales, opacities, colors, viewmats, Ks, width, height = (
        _tilted_surfel(device)
    )
    # a second surfel behind the camera is culled
    means = torch.cat([means, torch.tensor([[0.0, 0.0, -2.0]], device=device)])
    quats, scales = quats.repeat(2, 1), scales.repeat(2, 1)
    opacities, colors = opacities.repeat(2), colors.repeat(2, 1)
    means.requires_grad_(True)
    for _ in range(3):
        # leave NaN-filled blocks of the normals' size in the caching allocator
        blocks = [torch.full((1, 2, 3), float("nan"), device=device) for _ in range(8)]
        del blocks
        out = rasterization_2dgs(
            means,
            quats,
            scales,
            opacities,
            colors,
            viewmats,
            Ks,
            width,
            height,
            backgrounds=torch.zeros(1, 3, device=device),
            render_mode="RGB+ED",
            depth_model="rade",
        )
        assert out[6]["radii"][0, 1] == 0
        (grad,) = torch.autograd.grad(out[0][..., 3].sum() + out[5].sum(), means)
        assert torch.isfinite(grad).all()


@cuda
def test_rade_rejects_sparse_grad():
    """The planes are PyTorch ops on the parameters: their gradients are dense."""
    from gsplat import rasterization, rasterization_2dgs

    device = torch.device("cuda:0")
    means, quats, scales = _random_gaussians(8, device=device)
    viewmats, Ks, width, height = _camera(device=device)
    args = (means, quats, scales, torch.ones(8, device=device))
    args += (torch.rand(8, 3, device=device), viewmats, Ks, width, height)
    for fn in (rasterization, rasterization_2dgs):
        with pytest.raises(ValueError, match="sparse_grad"):
            fn(
                *args,
                packed=True,
                sparse_grad=True,
                render_mode="RGB+ED",
                depth_model="rade",
            )


@cuda
@pytest.mark.parametrize("channels", [3, 9, 33])
def test_median_ids_agree_and_leave_images_unchanged(channels):
    from gsplat._helper import load_test_data
    from gsplat.cuda._wrapper import (
        fully_fused_projection,
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels,
    )

    device = torch.device("cuda:0")
    means, quats, scales, opacities, _, viewmats, Ks, width, height = load_test_data(
        device=device,
        data_path=os.path.join(os.path.dirname(__file__), "../assets/test_garden.npz"),
    )
    C = len(Ks)
    radii, means2d, depths, conics, _ = fully_fused_projection(
        means, None, quats, scales * 0.1, viewmats, Ks, width, height
    )
    tw, th = math.ceil(width / 16), math.ceil(height / 16)
    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, 16, tw, th)
    offsets = isect_offset_encode(isect_ids, C, tw, th)
    colors = torch.rand(C, len(means), channels, device=device)
    args = (
        means2d,
        conics,
        colors,
        opacities.repeat(C, 1),
        width,
        height,
        16,
        offsets,
        flatten_ids,
    )
    outputs = {}
    for forward in ("pixel", "subtile"):
        plain = rasterize_to_pixels(*args, forward=forward)
        with_ids = rasterize_to_pixels(*args, forward=forward, return_median_ids=True)
        assert len(plain) == 2 and len(with_ids) == 3
        torch.testing.assert_close(with_ids[0], plain[0], atol=0, rtol=0)
        torch.testing.assert_close(with_ids[1], plain[1], atol=0, rtol=0)
        outputs[forward] = with_ids[2]
    assert outputs["pixel"].dtype == torch.int32
    torch.testing.assert_close(outputs["pixel"], outputs["subtile"], atol=0, rtol=0)


def _tilted_surfel(device):
    """One opaque surfel, tilted 50 degrees about y, 3 m in front of the camera."""
    angle = math.radians(50.0)
    quat = torch.tensor(
        [[math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0]], device=device
    )
    means = torch.tensor([[0.1, -0.05, 3.0]], device=device)
    scales = torch.tensor([[0.4, 0.3, 1e-6]], device=device)
    opacities = torch.tensor([0.99], device=device)
    colors = torch.rand(1, 3, device=device)
    viewmats = torch.eye(4, device=device)[None]
    K = torch.tensor(
        [[150.0, 0.0, 48.0], [0.0, 150.0, 40.0], [0.0, 0.0, 1.0]], device=device
    )[None]
    return means, quat, scales, opacities, colors, viewmats, K, 96, 80


@cuda
@pytest.mark.parametrize("forward", ["pixel", "subtile"])
def test_rasterization_2dgs_rade(forward):
    from gsplat import rasterization_2dgs
    from gsplat.cuda._torch_impl import _quat_to_rotmat

    device = torch.device("cuda:0")
    means, quats, scales, opacities, colors, viewmats, Ks, width, height = (
        _tilted_surfel(device)
    )
    kwargs = dict(
        backgrounds=torch.rand(1, 3, device=device),
        render_mode="RGB+ED",
        distloss=True,
        depth_mode="median",
        normals_coordinate="camera",
        rasterize_forward=forward,
    )
    args = (means, quats, scales, opacities, colors, viewmats, Ks, width, height)
    center = rasterization_2dgs(*args, **kwargs)
    rade = rasterization_2dgs(*args, depth_model="rade", **kwargs)
    # colours, alphas, normals and distortion (centre z) are unchanged
    for i in (1, 2, 4):
        torch.testing.assert_close(rade[i], center[i], atol=0, rtol=0)
    torch.testing.assert_close(rade[0][..., :3], center[0][..., :3], atol=0, rtol=0)

    # exact ray-plane depth of the surfel at each pixel centre
    n = _quat_to_rotmat(quats)[0, :, 2]
    u = torch.arange(width, device=device) + 0.5
    v = torch.arange(height, device=device) + 0.5
    x = ((u - Ks[0, 0, 2]) / Ks[0, 0, 0])[None, :]
    y = ((v - Ks[0, 1, 2]) / Ks[0, 1, 1])[:, None]
    exact = (n @ means[0]) / (n[0] * x + n[1] * y + n[2])
    opaque = rade[1][0, ..., 0] > 0.9
    assert opaque.sum() > 50
    for depth in (rade[0][0, ..., 3], rade[5][0, ..., 0]):
        # second-order error of the linearised plane, under 1 % here
        rel = ((depth - exact).abs() / exact)[opaque]
        assert rel.max() < 1e-2, rel.max()
        # the centre z is off by up to the plane's depth range
        rel_center = ((center[5][0, ..., 0] - exact).abs() / exact)[opaque]
        assert rel_center.max() > 5 * rel.max()
