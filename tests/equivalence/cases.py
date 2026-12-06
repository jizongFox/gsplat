"""Rendering cases whose outputs and gradients are compared against a frozen
baseline (see README.md).

Each case renders one seeded scene through the public API (`rasterization` or
`rasterization_2dgs`), backpropagates a fixed random weighting of every rendered
output, and returns the outputs, the per-Gaussian projection results and the
gradients of every input.
"""

import hashlib
import math
import typing as t
from dataclasses import dataclass, field

import torch
from jaxtyping import Float
from torch import Tensor

from gsplat.rendering import rasterization, rasterization_2dgs

WIDTH, HEIGHT = 160, 120
N_GAUSSIANS = 3000


@dataclass(frozen=True)
class Case:
    name: str
    primitive: t.Literal["3dgs", "2dgs"]
    options: t.Dict[str, t.Any] = field(default_factory=dict)
    n_cameras: int = 1
    # None: post-activation colors with `channels` channels instead of SH.
    sh_degree: t.Optional[int] = 3
    channels: int = 3
    backgrounds: bool = False
    # 3DGS only: pass covariance matrices instead of quats and scales.
    covars: bool = False


def _generator(*parts: str) -> torch.Generator:
    digest = hashlib.sha256("/".join(parts).encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:4], "little"))


def _cameras(case: Case) -> t.Dict[str, Tensor]:
    """Camera 0 at the origin looking down +z; later cameras slightly moved,
    rotated and with different intrinsics."""
    ortho = case.options.get("camera_model") == "ortho"
    focal = WIDTH / 8.0 if ortho else WIDTH * 0.8
    viewmats, Ks = [], []
    for c in range(case.n_cameras):
        angle = 0.05 * c
        viewmat = torch.eye(4)
        viewmat[:3, :3] = torch.tensor(
            [
                [math.cos(angle), 0.0, math.sin(angle)],
                [0.0, 1.0, 0.0],
                [-math.sin(angle), 0.0, math.cos(angle)],
            ]
        )
        viewmat[:3, 3] = torch.tensor([0.1 * c, -0.05 * c, 0.0])
        K = torch.tensor(
            [
                [focal * (1 + 0.1 * c), 0.0, WIDTH / 2 + 3.0 * c],
                [0.0, focal * (1 - 0.05 * c), HEIGHT / 2 - 2.0 * c],
                [0.0, 0.0, 1.0],
            ]
        )
        viewmats.append(viewmat)
        Ks.append(K)
    return {"viewmats": torch.stack(viewmats), "Ks": torch.stack(Ks)}


def _covars(
    quats: Float[Tensor, "N 4"], scales: Float[Tensor, "N 3"]
) -> Float[Tensor, "N 3 3"]:
    w, x, y, z = torch.nn.functional.normalize(quats, dim=-1).unbind(-1)
    R = torch.stack(
        [
            torch.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1
            ),
            torch.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1
            ),
            torch.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        dim=-2,
    )
    M = R * scales[:, None, :]
    return M @ M.transpose(-1, -2)


def _scene(case: Case) -> t.Dict[str, Tensor]:
    """Gaussians in front of the cameras, 5% of them very close to the camera
    plane (large or unbounded 2DGS footprints)."""
    g = _generator("scene", case.primitive)
    N = N_GAUSSIANS
    z = 2.0 + 4.0 * torch.rand(N, generator=g)
    n_near = N // 20
    z[:n_near] = 0.02 + 0.3 * torch.rand(n_near, generator=g)
    xy = (torch.rand(N, 2, generator=g) * 2 - 1) * z[:, None] * 0.6
    quats = torch.randn(N, 4, generator=g)
    scales = torch.exp(torch.randn(N, 3, generator=g) * 0.6 - 2.5)
    scene = {
        "means": torch.cat([xy, z[:, None]], dim=-1),
        "opacities": torch.sigmoid(torch.randn(N, generator=g)),
    }
    if case.covars:
        scene["covars"] = _covars(quats, scales)
    else:
        scene["quats"] = quats
        scene["scales"] = scales

    g = _generator("colors", case.primitive, str(case.sh_degree), str(case.channels))
    if case.sh_degree is None:
        scene["colors"] = torch.rand(N, case.channels, generator=g)
        color_channels = case.channels
    else:
        scene["colors"] = torch.randn(N, 16, 3, generator=g) * 0.3
        color_channels = 3
    if case.backgrounds:
        scene["backgrounds"] = torch.rand(
            case.n_cameras, color_channels, generator=_generator("bg", case.name)
        )
    scene.update(_cameras(case))
    return scene


def _weighted_sum(*, case: Case, key: str, value: Tensor) -> Tensor:
    weight = torch.randn(value.shape, generator=_generator("weight", case.name, key))
    return (value * weight.to(value.device)).sum()


def run_case(case: Case) -> t.Dict[str, Tensor]:
    """Render, backpropagate, and return every compared quantity on the CPU."""
    leaves = {k: v.cuda() for k, v in _scene(case).items()}
    for k, v in leaves.items():
        v.requires_grad_(k != "backgrounds")
    kwargs = dict(leaves)
    if case.covars:
        kwargs.update(quats=None, scales=None)
    common = dict(width=WIDTH, height=HEIGHT, sh_degree=case.sh_degree, **case.options)

    if case.primitive == "3dgs":
        colors, alphas, meta = rasterization(**kwargs, **common)
        outputs = {"colors": colors, "alphas": alphas}
        projected = ["means2d", "depths", "conics"]
    else:
        colors, alphas, normals, surf_normals, distort, median, meta = (
            rasterization_2dgs(**kwargs, **common)
        )
        outputs = {
            "colors": colors,
            "alphas": alphas,
            "normals": normals,
            "surf_normals": surf_normals,
            "distort": distort,
            "median": median,
        }
        projected = ["means2d", "depths", "ray_transforms", "normals"]
    meta["means2d"].retain_grad()

    loss = sum(
        _weighted_sum(case=case, key=k, value=v)
        for k, v in outputs.items()
        if isinstance(v, Tensor) and v.requires_grad
    )
    loss.backward()

    result = {f"out/{k}": v for k, v in outputs.items() if isinstance(v, Tensor)}
    result["meta/radii"] = meta["radii"]
    for k in projected:
        result[f"meta/{k}"] = meta[k]
    for k, v in leaves.items():
        if v.grad is not None:
            result[f"grad/{k}"] = v.grad
    result["grad/means2d"] = meta["means2d"].grad
    absgrad = getattr(meta["means2d"], "absgrad", None)
    if absgrad is not None:
        result["absgrad/means2d"] = absgrad
    if case.primitive == "2dgs":
        result["grad/gradient_2dgs"] = meta["gradient_2dgs"].grad
    return {k: v.detach().cpu() for k, v in result.items()}


_DC_3DGS = dict(
    render_mode="RGB+ED",
    compact_box=True,
    rasterize_forward="subtile",
    absgrad=True,
    radius_clip=0.5,
)
_DC_2DGS = dict(
    render_mode="RGB+ED",
    normals_coordinate="camera",
    compact_box=True,
    rasterize_forward="subtile",
    radius_clip=0.5,
)
_RGB_ED = dict(render_mode="RGB+ED")

CASES = [
    # 3DGS
    Case("3dgs_rgb_sh3", "3dgs"),
    Case("3dgs_rgb_ed_sh0_bg", "3dgs", _RGB_ED, sh_degree=0, backgrounds=True),
    Case("3dgs_d", "3dgs", dict(render_mode="D")),
    Case("3dgs_ed", "3dgs", dict(render_mode="ED")),
    Case("3dgs_features40", "3dgs", sh_degree=None, channels=40),
    Case("3dgs_two_cameras", "3dgs", n_cameras=2),
    Case("3dgs_compact_box_sweep", "3dgs", dict(compact_box=True, **_RGB_ED)),
    Case(
        "3dgs_compact_box_rect_min",
        "3dgs",
        dict(compact_box=True, compact_box_impl="rect_min"),
    ),
    Case("3dgs_subtile", "3dgs", dict(rasterize_forward="subtile", **_RGB_ED)),
    Case("3dgs_warp_private", "3dgs", dict(rasterize_backward="warp_private")),
    Case("3dgs_antialiased", "3dgs", dict(rasterize_mode="antialiased")),
    Case("3dgs_absgrad", "3dgs", dict(absgrad=True)),
    Case("3dgs_ortho", "3dgs", dict(camera_model="ortho")),
    Case("3dgs_fisheye", "3dgs", dict(camera_model="fisheye")),
    Case("3dgs_covars", "3dgs", covars=True),
    Case("3dgs_dc_like", "3dgs", _DC_3DGS, sh_degree=0, backgrounds=True),
    # 2DGS ("RGB+D" and "RGB+ED" need backgrounds)
    Case("2dgs_rgb", "2dgs"),
    Case("2dgs_rgb_ed", "2dgs", _RGB_ED, backgrounds=True),
    Case("2dgs_rgb_d", "2dgs", dict(render_mode="RGB+D"), backgrounds=True),
    Case("2dgs_distloss", "2dgs", dict(distloss=True, **_RGB_ED), backgrounds=True),
    Case("2dgs_median", "2dgs", dict(depth_mode="median", **_RGB_ED), backgrounds=True),
    Case(
        "2dgs_normals_camera",
        "2dgs",
        dict(normals_coordinate="camera", **_RGB_ED),
        backgrounds=True,
    ),
    Case(
        "2dgs_subtile",
        "2dgs",
        dict(rasterize_forward="subtile", **_RGB_ED),
        backgrounds=True,
    ),
    Case(
        "2dgs_depth_intersection",
        "2dgs",
        dict(depth_source="intersection", **_RGB_ED),
        backgrounds=True,
    ),
    Case("2dgs_compact_box_sweep", "2dgs", dict(compact_box=True)),
    Case(
        "2dgs_compact_box_rect_min",
        "2dgs",
        dict(compact_box=True, compact_box_impl="rect_min"),
    ),
    Case("2dgs_absgrad", "2dgs", dict(absgrad=True)),
    Case("2dgs_two_cameras", "2dgs", _RGB_ED, n_cameras=2, backgrounds=True),
    Case("2dgs_sh0", "2dgs", sh_degree=0),
    Case("2dgs_dc_like", "2dgs", _DC_2DGS, sh_degree=0, backgrounds=True),
]
