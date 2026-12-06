import inspect
import math

import pytest
import torch

device = torch.device("cuda:0")
# rasterization_2dgs's meta holds both depths and both medians
META_DEPTHS = (
    "render_depth_center",
    "render_depth_intersection",
    "render_median_center",
    "render_median_intersection",
)


def _make_grad_K_2dgs_inputs(
    *,
    c: int = 1,
    n: int = 16,
    device: torch.device | str = "cpu",
    visible_fraction: float = 0.5,
):
    torch.manual_seed(42 + c + n)
    Ks = torch.eye(3, device=device, dtype=torch.float32).repeat(c, 1, 1)
    Ks[:, 0, 0] = 500 + torch.rand(c, device=device) * 300
    Ks[:, 1, 1] = 500 + torch.rand(c, device=device) * 300
    Ks[:, 0, 2] = 320 + torch.rand(c, device=device) * 10
    Ks[:, 1, 2] = 240 + torch.rand(c, device=device) * 10
    ray_transforms = torch.randn(c, n, 3, 3, device=device)
    v_ray_transforms = torch.randn(c, n, 3, 3, device=device)
    radii = (torch.rand(c, n, device=device) < visible_fraction).to(torch.int32)
    return Ks, ray_transforms, v_ray_transforms, radii


def test_grad_K_2dgs_direct_matches_reference():
    from gsplat.cuda._wrapper import _grad_K_2dgs_direct, _grad_K_2dgs_reference

    Ks, ray_transforms, v_ray_transforms, radii = _make_grad_K_2dgs_inputs(
        c=1, n=32
    )

    grad_K = _grad_K_2dgs_direct(
        Ks=Ks,
        ray_transforms=ray_transforms,
        v_ray_transforms=v_ray_transforms,
        radii=radii,
    )
    expected = _grad_K_2dgs_reference(
        Ks=Ks,
        ray_transforms=ray_transforms,
        v_ray_transforms=v_ray_transforms,
        radii=radii,
    )

    torch.testing.assert_close(grad_K, expected)


def test_grad_K_2dgs_visible_single_camera_matches_reference():
    from gsplat.cuda._wrapper import (
        _grad_K_2dgs_reference,
        _grad_K_2dgs_visible_single_camera,
    )

    Ks, ray_transforms, v_ray_transforms, radii = _make_grad_K_2dgs_inputs(
        c=1, n=48, visible_fraction=0.25
    )

    grad_K = _grad_K_2dgs_visible_single_camera(
        Ks=Ks,
        ray_transforms=ray_transforms,
        v_ray_transforms=v_ray_transforms,
        radii=radii,
    )
    expected = _grad_K_2dgs_reference(
        Ks=Ks,
        ray_transforms=ray_transforms,
        v_ray_transforms=v_ray_transforms,
        radii=radii,
    )

    torch.testing.assert_close(grad_K, expected)


def test_grad_K_2dgs_dispatcher_uses_requested_implementation(monkeypatch):
    from gsplat.cuda._wrapper import (
        _grad_K_2dgs_from_env,
        _grad_K_2dgs_visible_single_camera,
    )

    Ks, ray_transforms, v_ray_transforms, radii = _make_grad_K_2dgs_inputs(
        c=1, n=24, visible_fraction=0.5
    )
    monkeypatch.setenv("GSPLAT_GRAD_K_2DGS_IMPL", "visible_single_camera")

    grad_K = _grad_K_2dgs_from_env(
        Ks=Ks,
        ray_transforms=ray_transforms,
        v_ray_transforms=v_ray_transforms,
        radii=radii,
    )
    expected = _grad_K_2dgs_visible_single_camera(
        Ks=Ks,
        ray_transforms=ray_transforms,
        v_ray_transforms=v_ray_transforms,
        radii=radii,
    )

    torch.testing.assert_close(grad_K, expected)


def test_grad_K_2dgs_packed_direct_inverts_each_camera_once(monkeypatch):
    from gsplat.cuda._wrapper import _grad_K_2dgs_packed_direct

    Ks, ray_transforms_dense, v_ray_transforms_dense, _ = _make_grad_K_2dgs_inputs(
        c=3, n=4
    )
    camera_ids = torch.tensor([0, 1, 1, 2, 0, 2], dtype=torch.int64)
    gaussian_ids = torch.tensor([0, 1, 3, 2, 2, 0], dtype=torch.int64)
    ray_transforms = ray_transforms_dense[camera_ids, gaussian_ids]
    v_ray_transforms = v_ray_transforms_dense[camera_ids, gaussian_ids]
    original_inverse = torch.Tensor.inverse
    inverse_shapes = []

    def _record_inverse(tensor):
        inverse_shapes.append(tuple(tensor.shape))
        return original_inverse(tensor)

    monkeypatch.setattr(torch.Tensor, "inverse", _record_inverse)

    grad_K = _grad_K_2dgs_packed_direct(
        Ks=Ks,
        camera_ids=camera_ids,
        ray_transforms=ray_transforms,
        v_ray_transforms=v_ray_transforms,
    )

    assert inverse_shapes == [(Ks.shape[0], 3, 3)]
    assert grad_K.shape == Ks.shape


def test_grad_K_2dgs_packed_direct_avoids_tensor_bool_accumulation(monkeypatch):
    from gsplat.cuda._wrapper import _grad_K_2dgs_packed_direct

    Ks, ray_transforms_dense, v_ray_transforms_dense, _ = _make_grad_K_2dgs_inputs(
        c=3, n=4
    )
    camera_ids = torch.tensor([0, 1, 1, 2, 0, 2], dtype=torch.int64)
    gaussian_ids = torch.tensor([0, 1, 3, 2, 2, 0], dtype=torch.int64)
    ray_transforms = ray_transforms_dense[camera_ids, gaussian_ids]
    v_ray_transforms = v_ray_transforms_dense[camera_ids, gaussian_ids]

    def _forbid_tensor_bool(_tensor):
        raise AssertionError("packed accumulation should not convert tensors to bool")

    monkeypatch.setattr(torch.Tensor, "__bool__", _forbid_tensor_bool)

    grad_K = _grad_K_2dgs_packed_direct(
        Ks=Ks,
        camera_ids=camera_ids,
        ray_transforms=ray_transforms,
        v_ray_transforms=v_ray_transforms,
    )

    assert grad_K.shape == Ks.shape


def test_v_viewmats_2dgs_packed_avoids_tensor_bool_accumulation(monkeypatch):
    from gsplat.cuda._wrapper import _v_viewmats_2dgs_packed

    torch.manual_seed(42)
    C, N = 3, 5
    camera_ids = torch.tensor([0, 1, 1, 2, 0, 2], dtype=torch.int64)
    gaussian_ids = torch.tensor([0, 1, 3, 2, 4, 0], dtype=torch.int64)
    means = torch.randn(N, 3)
    quats = torch.randn(N, 4)
    scales = torch.rand(N, 3) + 0.1
    viewmats = torch.eye(4).repeat(C, 1, 1)
    Ks = torch.eye(3).repeat(C, 1, 1)
    v_ray_transforms = torch.randn(camera_ids.shape[0], 3, 3)

    def _forbid_tensor_bool(_tensor):
        raise AssertionError("packed accumulation should not convert tensors to bool")

    monkeypatch.setattr(torch.Tensor, "__bool__", _forbid_tensor_bool)

    v_viewmats = _v_viewmats_2dgs_packed(
        means=means,
        quats=quats,
        scales=scales,
        viewmats=viewmats,
        Ks=Ks,
        camera_ids=camera_ids,
        gaussian_ids=gaussian_ids,
        v_ray_transforms=v_ray_transforms,
    )

    assert v_viewmats.shape == viewmats.shape


def test_fully_fused_projection_packed_2dgs_backward_return_arity(monkeypatch):
    import gsplat.cuda._wrapper as wrapper

    class Ctx:
        pass

    C, N, nnz = 1, 2, 2
    camera_ids = torch.zeros(nnz, dtype=torch.int64)
    gaussian_ids = torch.arange(nnz, dtype=torch.int64)
    means = torch.randn(N, 3)
    quats = torch.randn(N, 4)
    scales = torch.randn(N, 3)
    viewmats = torch.eye(4).repeat(C, 1, 1)
    Ks = torch.eye(3).repeat(C, 1, 1)
    ray_transforms = torch.randn(nnz, 3, 3)

    ctx = Ctx()
    ctx.saved_tensors = (
        camera_ids,
        gaussian_ids,
        means,
        quats,
        scales,
        viewmats,
        Ks,
        ray_transforms,
    )
    ctx.width = 32
    ctx.height = 24
    ctx.sparse_grad = False
    ctx.needs_input_grad = (
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    )

    def make_lazy_cuda_func(name):
        assert name == "fully_fused_projection_packed_bwd_2dgs"

        def bwd(*args):
            return (
                torch.zeros_like(means),
                torch.zeros_like(quats),
                torch.zeros_like(scales),
                torch.zeros_like(viewmats),
            )

        return bwd

    monkeypatch.setattr(wrapper, "_make_lazy_cuda_func", make_lazy_cuda_func)
    monkeypatch.setattr(
        wrapper, "_v_viewmats_2dgs_packed", lambda **kwargs: torch.zeros_like(viewmats)
    )
    monkeypatch.setattr(
        wrapper, "_grad_K_2dgs_packed_direct", lambda **kwargs: torch.zeros_like(Ks)
    )

    result = wrapper._FullyFusedProjectionPacked2DGS.backward(
        ctx,
        None,
        None,
        None,
        torch.zeros(nnz, 2),
        torch.zeros(nnz),
        torch.zeros(nnz, 3, 3),
        torch.zeros(nnz, 3),
    )
    n_forward_inputs = (
        len(inspect.signature(wrapper._FullyFusedProjectionPacked2DGS.forward).parameters)
        - 1
    )

    assert len(result) == n_forward_inputs


@pytest.fixture
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_data():
    N = 2
    xs = torch.linspace(-1, 1, N, device=device)
    ys = torch.linspace(-1, 1, N, device=device)
    xys = torch.stack(torch.meshgrid(xs, ys), dim=-1).reshape(-1, 2)
    zs = torch.ones_like(xys[:, :1]) * 3
    means = torch.cat([xys, zs], dim=-1)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0]], device=device).repeat(len(means), 1)
    scales = torch.ones_like(means)
    scales[..., :2] *= 0.1
    opacities = torch.ones(1, len(means), device=device) * 0.5
    colors = torch.rand(1, len(means), 3, device=device)
    viewmats = torch.eye(4, device=device).reshape(1, 4, 4)
    # W, H = 24, 20
    W, H = 640, 480
    fx, fy, cx, cy = W, W, W // 2, H // 2
    Ks = torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], device=device
    ).reshape(1, 3, 3)
    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "viewmats": viewmats,
        "Ks": Ks,
        "width": W,
        "height": H,
    }


def _make_two_camera_inputs(test_data):
    viewmats = test_data["viewmats"].repeat(2, 1, 1).clone()
    Ks = test_data["Ks"].repeat(2, 1, 1).clone()
    Ks[1, 0, 0] *= 0.75
    Ks[1, 1, 1] *= 1.25
    Ks[1, 0, 2] += 17.0
    Ks[1, 1, 2] -= 11.0
    return viewmats, Ks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_projection_2dgs(test_data):
    from gsplat.cuda._torch_impl_2dgs import _fully_fused_projection_2dgs
    from gsplat.cuda._wrapper import fully_fused_projection_2dgs

    torch.manual_seed(42)

    Ks = test_data["Ks"]
    viewmats = test_data["viewmats"]
    height = test_data["height"]
    width = test_data["width"]
    quats = test_data["quats"]
    scales = test_data["scales"]
    means = test_data["means"]
    viewmats.requires_grad = True
    Ks.requires_grad = True
    quats.requires_grad = True
    scales.requires_grad = True
    means.requires_grad = True

    # forward
    _radii, _means2d, _depths, _ray_transforms, _normals, *_ = (
        _fully_fused_projection_2dgs(means, quats, scales, viewmats, Ks, width, height)
    )
    _ray_transforms = _ray_transforms.permute(
        (0, 1, 3, 2)
    )  # the torch reference returns the transposed ray transform

    radii, means2d, depths, ray_transforms, normals = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )

    # TODO (WZ): is the following true for 2dgs as while?
    # radii is integer so we allow for 1 unit difference
    valid = (radii > 0) & (_radii > 0)
    torch.testing.assert_close(radii, _radii, rtol=0, atol=1)
    torch.testing.assert_close(means2d[valid], _means2d[valid], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(depths[valid], _depths[valid], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        ray_transforms[valid], _ray_transforms[valid], rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(normals[valid], _normals[valid], rtol=1e-4, atol=1e-4)

    # backward
    v_means2d = torch.randn_like(means2d) * radii[..., None]
    v_depths = torch.randn_like(depths) * radii
    v_ray_transforms = torch.randn_like(ray_transforms) * radii[..., None, None]
    v_normals = torch.randn_like(normals) * radii[..., None]

    v_viewmats, v_Ks, v_quats, v_scales, v_means = torch.autograd.grad(
        (means2d * v_means2d).sum()
        + (depths * v_depths).sum()
        + (ray_transforms * v_ray_transforms).sum()
        + (normals * v_normals).sum(),
        (viewmats, Ks, quats, scales, means),
    )
    _v_viewmats, _v_Ks, _v_quats, _v_scales, _v_means = torch.autograd.grad(
        (_means2d * v_means2d).sum()
        + (_depths * v_depths).sum()
        + (_ray_transforms * v_ray_transforms).sum()
        + (_normals * v_normals).sum(),
        (viewmats, Ks, quats, scales, means),
    )

    torch.testing.assert_close(v_viewmats, _v_viewmats, rtol=1e-3, atol=1e-3)
    _v_Ks_supported = torch.zeros_like(_v_Ks)
    _v_Ks_supported[:, 0, 0] = _v_Ks[:, 0, 0]
    _v_Ks_supported[:, 1, 1] = _v_Ks[:, 1, 1]
    _v_Ks_supported[:, 0, 2] = _v_Ks[:, 0, 2]
    _v_Ks_supported[:, 1, 2] = _v_Ks[:, 1, 2]
    torch.testing.assert_close(v_Ks, _v_Ks_supported, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v_quats, _v_quats, rtol=2e-1, atol=1e-2)
    torch.testing.assert_close(
        v_scales[..., :2], _v_scales[..., :2], rtol=1e-1, atol=2e-1
    )
    torch.testing.assert_close(v_means, _v_means, rtol=1e-2, atol=6e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("packed", [False, True])
def test_projection_2dgs_ray_transforms_grad_is_total(test_data, packed: bool):
    """means2d and depths are functions of the ray transform M, so the gradient
    autograd gives the returned ray_transforms must include their terms."""
    from gsplat.cuda._wrapper import fully_fused_projection_2dgs

    torch.manual_seed(0)
    viewmats, Ks = _make_two_camera_inputs(test_data)
    outputs = fully_fused_projection_2dgs(
        test_data["means"].detach().clone().requires_grad_(True),
        test_data["quats"],
        test_data["scales"],
        viewmats,
        Ks,
        test_data["width"],
        test_data["height"],
        packed=packed,
    )
    radii, means2d, depths, ray_transforms, _ = outputs[-5:]
    ray_transforms.retain_grad()
    visible = radii > 0
    assert visible.any()
    v_means2d = torch.randn_like(means2d)
    v_depths = torch.randn_like(depths)
    v_ray_transforms = torch.randn_like(ray_transforms)
    loss = (
        (means2d * v_means2d)[visible].sum()
        + (depths * v_depths)[visible].sum()
        + (ray_transforms * v_ray_transforms)[visible].sum()
    )
    loss.backward()

    # means2d = (S_02, S_12) / S_22 with S = M diag(1, 1, -1) M^T, depths = M[2, 2]
    M = ray_transforms.detach()[visible].double().requires_grad_(True)
    d = torch.tensor([1.0, 1.0, -1.0], device=device, dtype=torch.float64)
    S_02 = (M[:, 0] * M[:, 2] * d).sum(-1)
    S_12 = (M[:, 1] * M[:, 2] * d).sum(-1)
    S_22 = (M[:, 2] * M[:, 2] * d).sum(-1)
    ref_means2d = torch.stack([S_02, S_12], dim=-1) / S_22[:, None]
    ref_loss = (
        (ref_means2d * v_means2d[visible].double()).sum()
        + (M[:, 2, 2] * v_depths[visible].double()).sum()
        + (M * v_ray_transforms[visible].double()).sum()
    )
    (expected,) = torch.autograd.grad(ref_loss, M)

    torch.testing.assert_close(
        ray_transforms.grad[visible].double(), expected, rtol=1e-4, atol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_projection_2dgs_normal_viewmat_grad(test_data):
    from gsplat.cuda._torch_impl_2dgs import _fully_fused_projection_2dgs
    from gsplat.cuda._wrapper import fully_fused_projection_2dgs

    torch.manual_seed(7)

    Ks = test_data["Ks"]
    viewmats = test_data["viewmats"]
    height = test_data["height"]
    width = test_data["width"]
    quats = test_data["quats"]
    scales = test_data["scales"]
    means = test_data["means"]
    viewmats.requires_grad = True

    _radii, _, _, _, _normals, *_ = _fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )
    radii, _, _, _, normals = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )
    valid = (radii > 0) & (_radii > 0)
    v_normals = torch.randn_like(normals) * valid[..., None]

    (v_viewmats,) = torch.autograd.grad((normals * v_normals).sum(), (viewmats,))
    (_v_viewmats,) = torch.autograd.grad((_normals * v_normals).sum(), (viewmats,))

    torch.testing.assert_close(v_viewmats, _v_viewmats, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_projection_2dgs_degenerate_surfel_has_zero_radius():
    from gsplat.cuda._wrapper import fully_fused_projection_2dgs

    # The camera turns the surfel's first axis (scale 2) onto the view direction
    # at depth 2, so the third row M_w of the ray transform is exactly (2, 0, 2) and the
    # dual conic entry S_22 = sum((1, 1, -1) * M_w * M_w) is exactly 0.
    N = 1 << 20
    means = torch.tensor([[2.0, 0.0, 0.0]], device=device).repeat(N, 1)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(N, 1)
    scales = torch.tensor([[2.0, 1.0, 1.0]], device=device).repeat(N, 1)
    viewmats = torch.tensor(
        [
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        device=device,
    )[None]
    Ks = torch.tensor(
        [[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]], device=device
    )[None]
    # radii is allocated uninitialized: leave a block of its size holding 7s.
    poison = torch.full((1, N), 7, dtype=torch.int32, device=device)
    del poison

    radii, *_ = fully_fused_projection_2dgs(means, quats, scales, viewmats, Ks, 64, 64)

    assert bool((radii == 0).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_projection_2dgs_means2d_grad_tilted_surfels():
    from gsplat.cuda._torch_impl_2dgs import _fully_fused_projection_2dgs
    from gsplat.cuda._wrapper import fully_fused_projection_2dgs

    # Tilted surfels give the third ray transform row M_w non-zero x / y, where
    # d(S_02 / S_22) / dM_w needs the full S_02 (S_12 for y). Surfels facing the
    # camera hide a missing cross term, so test_data alone cannot catch it.
    torch.manual_seed(0)
    N, W, H = 256, 320, 240
    means = torch.randn(N, 3, device=device) * torch.tensor([0.8, 0.6, 0.3], device=device)
    means[:, 2] += 4.0
    quats = torch.randn(N, 4, device=device)
    scales = torch.rand(N, 3, device=device) * 0.2 + 0.05
    viewmats = torch.eye(4, device=device)[None]
    Ks = torch.tensor(
        [[300.0, 0.0, W / 2], [0.0, 300.0, H / 2], [0.0, 0.0, 1.0]], device=device
    )[None]

    inputs = [x.clone().requires_grad_(True) for x in (means, quats, scales)]
    radii, means2d, *_ = fully_fused_projection_2dgs(*inputs, viewmats, Ks, W, H)
    _inputs = [x.double().requires_grad_(True) for x in (means, quats, scales)]
    _radii, _means2d, *_ = _fully_fused_projection_2dgs(
        *_inputs, viewmats.double(), Ks.double(), W, H
    )

    valid = (radii > 0) & (_radii > 0)
    assert int(valid.sum()) > N // 2
    v_means2d = torch.randn_like(means2d) * valid[..., None]
    grads = torch.autograd.grad((means2d * v_means2d).sum(), inputs)
    _grads = torch.autograd.grad((_means2d * v_means2d.double()).sum(), _inputs)

    for name, g, _g in zip(("means", "quats", "scales"), grads, _grads):
        if name == "scales":
            g, _g = g[..., :2], _g[..., :2]
        torch.testing.assert_close(
            g, _g.float(), rtol=1e-3, atol=1e-4 * float(_g.abs().max()), msg=name
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize(
    "sparse_grad",
    [
        False,
        # True  No Sparse-grad for now
    ],
)
def test_fully_fused_projection_packed_2dgs(
    test_data,
    sparse_grad: bool,
):
    from gsplat.cuda._wrapper import fully_fused_projection_2dgs

    torch.manual_seed(42)

    viewmats, Ks = _make_two_camera_inputs(test_data)
    height = test_data["height"]
    width = test_data["width"]
    quats = test_data["quats"].detach().clone().requires_grad_(True)
    scales = test_data["scales"].detach().clone().requires_grad_(True)
    means = test_data["means"].detach().clone().requires_grad_(True)
    viewmats = viewmats.detach().clone().requires_grad_(True)
    Ks = Ks.detach().clone().requires_grad_(True)

    (
        camera_ids,
        gaussian_ids,
        radii,
        means2d,
        depths,
        ray_transforms,
        normals,
    ) = fully_fused_projection_2dgs(
        means,
        quats,
        scales,
        viewmats,
        Ks,
        width,
        height,
        packed=True,
        sparse_grad=sparse_grad,
    )

    _radii, _means2d, _depths, _ray_transforms, _normals = fully_fused_projection_2dgs(
        means,
        quats,
        scales,
        viewmats,
        Ks,
        width,
        height,
        packed=False,
    )
    # recover packed tensors to full matrices for testing
    __radii = torch.sparse_coo_tensor(
        torch.stack([camera_ids, gaussian_ids]), radii, _radii.shape
    ).to_dense()
    __means2d = torch.sparse_coo_tensor(
        torch.stack([camera_ids, gaussian_ids]), means2d, _means2d.shape
    ).to_dense()
    __depths = torch.sparse_coo_tensor(
        torch.stack([camera_ids, gaussian_ids]), depths, _depths.shape
    ).to_dense()
    __ray_transforms = torch.sparse_coo_tensor(
        torch.stack([camera_ids, gaussian_ids]), ray_transforms, _ray_transforms.shape
    ).to_dense()
    __normals = torch.sparse_coo_tensor(
        torch.stack([camera_ids, gaussian_ids]), normals, _normals.shape
    ).to_dense()

    sel = (__radii > 0) & (_radii > 0)
    torch.testing.assert_close(__radii[sel], _radii[sel], rtol=0, atol=1)
    torch.testing.assert_close(__means2d[sel], _means2d[sel], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(__depths[sel], _depths[sel], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        __ray_transforms[sel], _ray_transforms[sel], rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(__normals[sel], _normals[sel], rtol=1e-4, atol=1e-4)

    # backward
    v_means2d = torch.randn_like(_means2d) * sel[..., None]
    v_depths = torch.randn_like(_depths) * sel
    v_ray_transforms = torch.randn_like(_ray_transforms) * sel[..., None, None]
    v_normals = torch.randn_like(_normals) * sel[..., None]
    _v_quats, _v_scales, _v_means = torch.autograd.grad(
        (_means2d * v_means2d).sum()
        + (_depths * v_depths).sum()
        + (_ray_transforms * v_ray_transforms).sum()
        + (_normals * v_normals).sum(),
        (quats, scales, means),
        retain_graph=True,
    )
    v_quats, v_scales, v_means = torch.autograd.grad(
        (means2d * v_means2d[__radii > 0]).sum()
        + (depths * v_depths[__radii > 0]).sum()
        + (ray_transforms * v_ray_transforms[__radii > 0]).sum()
        + (normals * v_normals[__radii > 0]).sum(),
        (quats, scales, means),
        retain_graph=True,
    )
    if sparse_grad:
        v_quats = v_quats.to_dense()
        v_scales = v_scales.to_dense()
        v_means = v_means.to_dense()

    torch.testing.assert_close(v_scales, _v_scales, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(v_means, _v_means, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v_quats, _v_quats, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
# @pytest.mark.parametrize("channels", [3, 32, 128])
def test_rasterize_to_pixels_2dgs(test_data):
    from gsplat.cuda._torch_impl_2dgs import _rasterize_to_pixels_2dgs
    from gsplat.cuda._wrapper import (
        fully_fused_projection_2dgs,
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels_2dgs,
    )

    Ks = test_data["Ks"]
    viewmats = test_data["viewmats"]
    height = test_data["height"]
    width = test_data["width"]
    quats = test_data["quats"]
    scales = test_data["scales"]
    means = test_data["means"]
    colors = test_data["colors"]
    opacities = test_data["opacities"]

    N = means.shape[0]
    C = viewmats.shape[0]

    radii, means2d, depths, ray_transforms, normals = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )

    colors = torch.concatenate((colors, depths.unsqueeze(-1)), dim=-1)
    backgrounds = torch.zeros((C, colors.shape[-1]), device=device)

    # Identify intersecting tiles
    tile_size = 16
    tile_width = math.ceil(width / float(tile_size))
    tile_height = math.ceil(height / float(tile_size))
    tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tile_width, tile_height
    )
    isect_offsets = isect_offset_encode(isect_ids, C, tile_width, tile_height)

    colors = colors.repeat(C, 1, 1)
    opacities = opacities.repeat(C, 1)
    normals = normals.repeat(C, 1, 1)
    densify = torch.zeros_like(means2d, device=means2d.device)

    means2d.requires_grad = True
    ray_transforms.requires_grad = True
    colors.requires_grad = True
    opacities.requires_grad = True
    backgrounds.requires_grad = True
    normals.requires_grad = True
    densify.requires_grad = True

    (
        render_colors,
        render_alphas,
        render_normals,
        _,
        render_median,
        *_,
    ) = rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        colors,
        opacities,
        normals,
        densify,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        distloss=True,
    )

    # ray_transforms_torch = ray_transforms.transpose(-1, -2).clone()
    _render_colors, _render_alphas, _render_normals = _rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        colors,
        normals,
        opacities,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
    )

    cuda_render = render_colors[0].detach().cpu()
    torch_render = _render_colors[0].detach().cpu()
    diff = (cuda_render - torch_render).abs()
    if diff.max() > 1e-5:
        print(f"DIFF > 1e-5, {diff.max()=} {diff.mean()=}")
        import os
        import imageio

        os.makedirs("renders", exist_ok=True)
        imageio.imwrite("renders/cuda_render.png", (255 * cuda_render).byte())
        imageio.imwrite("renders/torch_render.png", (255 * torch_render).byte())
        imageio.imwrite("renders/diff.png", (255 * diff).byte())

    v_render_colors = torch.rand_like(render_colors)
    v_render_alphas = torch.rand_like(render_alphas)
    v_render_normals = torch.rand_like(render_normals)

    (
        v_means2d,
        v_ray_transforms,
        v_colors,
        v_opacities,
        v_backgrounds,
        v_normals,
    ) = torch.autograd.grad(
        (render_colors * v_render_colors).sum()
        + (render_alphas * v_render_alphas).sum()
        + (render_normals * v_render_normals).sum(),
        (means2d, ray_transforms, colors, opacities, backgrounds, normals),
    )

    (
        _v_means2d,
        _v_ray_transforms,
        _v_colors,
        _v_opacities,
        _v_backgrounds,
        _v_normals,
    ) = torch.autograd.grad(
        (_render_colors * v_render_colors).sum()
        + (_render_alphas * v_render_alphas).sum()
        + (_render_normals * v_render_normals).sum(),
        (means2d, ray_transforms, colors, opacities, backgrounds, normals),
    )

    pairs = {
        "v_means2d": (v_means2d, _v_means2d),
        "v_ray_transforms": (v_ray_transforms, _v_ray_transforms),
        "v_colors": (v_colors, _v_colors),
        "v_opacities": (v_opacities, _v_opacities),
        "v_backgrounds": (v_backgrounds, _v_backgrounds),
        "v_normals": (v_normals, _v_normals),
    }
    for name, (v, _v) in pairs.items():
        diff = (v - _v).abs()
        print(f"{name=} {v.shape} {diff.max()=} {diff.mean()=}")

    # assert close forward
    torch.testing.assert_close(render_colors, _render_colors)
    torch.testing.assert_close(render_alphas, _render_alphas)
    torch.testing.assert_close(render_normals, _render_normals)

    # assert close backward
    torch.testing.assert_close(v_means2d, _v_means2d, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        v_ray_transforms, _v_ray_transforms, rtol=1e-3, atol=1e-3
    )
    torch.testing.assert_close(v_colors, _v_colors, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v_opacities, _v_opacities, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v_backgrounds, _v_backgrounds, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_normals, _v_normals, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_rasterize_to_pixels_2dgs_densify_grad_sums_all_tiles():
    from gsplat.cuda._wrapper import (
        fully_fused_projection_2dgs,
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels_2dgs,
    )

    torch.manual_seed(0)
    # Large translucent surfels, so many tiles accumulate the same gradients.
    N, width, height, tile_size = 64, 640, 480, 16
    means = torch.rand(N, 3, device=device) * 2 - 1
    means[:, 2] = means[:, 2] * 2 + 4
    quats = torch.nn.functional.normalize(torch.randn(N, 4, device=device), dim=-1)
    scales = torch.ones(N, 3, device=device)
    scales[:, :2] = torch.rand(N, 2, device=device) * 0.5 + 0.3
    viewmats = torch.eye(4, device=device)[None]
    Ks = torch.tensor(
        [[width, 0.0, width / 2], [0.0, width, height / 2], [0.0, 0.0, 1.0]],
        device=device,
    )[None]
    radii, means2d, depths, ray_transforms, normals = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )
    assert (radii > tile_size).sum() > N // 2

    tile_width = math.ceil(width / tile_size)
    tile_height = math.ceil(height / tile_size)
    _, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tile_width, tile_height
    )
    isect_offsets = isect_offset_encode(isect_ids, 1, tile_width, tile_height)
    ray_transforms = ray_transforms.detach().requires_grad_()
    densify = torch.zeros_like(means2d, requires_grad=True)
    render_colors, *_ = rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        torch.rand(1, N, 3, device=device),
        torch.full((1, N), 0.1, device=device),
        normals,
        densify,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
    )
    v_ray_transforms, v_densify = torch.autograd.grad(
        (render_colors * torch.rand_like(render_colors)).sum(),
        (ray_transforms, densify),
    )

    # Translation gradient of every tile, scaled by the surfel depth.
    expected = v_ray_transforms[..., :2, 2] * ray_transforms[..., 2:, 2]
    torch.testing.assert_close(v_densify, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_rasterize_to_pixels_2dgs_densify_grad_is_zero_for_culled_rows():
    from gsplat.cuda._wrapper import (
        fully_fused_projection_2dgs,
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels_2dgs,
    )

    torch.manual_seed(0)
    width, height, tile_size = 64, 48, 16
    # The second surfel is behind the camera.
    means = torch.tensor([[0.1, 0.1, 4.0], [0.0, 0.0, -1.0]], device=device)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(2, 1)
    scales = torch.full((2, 3), 0.5, device=device)
    viewmats = torch.eye(4, device=device)[None]
    Ks = torch.tensor(
        [[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]], device=device
    )[None]
    radii, means2d, depths, ray_transforms, normals = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )
    assert radii[0, 0] > 0 and radii[0, 1] == 0
    # Projection leaves culled rows unwritten; make that memory non-finite.
    ray_transforms[0, 1] = float("nan")

    tile_width = math.ceil(width / tile_size)
    tile_height = math.ceil(height / tile_size)
    _, isect_ids, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tile_width, tile_height
    )
    isect_offsets = isect_offset_encode(isect_ids, 1, tile_width, tile_height)
    densify = torch.zeros_like(means2d, requires_grad=True)
    render_colors, *_ = rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        torch.rand(1, 2, 3, device=device),
        torch.full((1, 2), 0.5, device=device),
        normals,
        densify,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
    )
    (v_densify,) = torch.autograd.grad(
        (render_colors * torch.rand_like(render_colors)).sum(), densify
    )

    assert v_densify[0, 0].abs().sum() > 0
    assert v_densify[0, 1].tolist() == [0.0, 0.0]


def test_rasterize_to_pixels_2dgs_rejects_densify_shape():
    from gsplat.cuda._wrapper import rasterize_to_pixels_2dgs

    with pytest.raises(AssertionError, match="densify"):
        rasterize_to_pixels_2dgs(
            torch.zeros(1, 2, 2),
            torch.zeros(1, 2, 3, 3),
            torch.zeros(1, 2, 3),
            torch.zeros(1, 2),
            torch.zeros(1, 2, 3),
            torch.zeros(1, 2, 3),
            16,
            16,
            16,
            torch.zeros(1, 1, 1, dtype=torch.int32),
            torch.zeros(0, dtype=torch.int32),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_isect_compact_box_2dgs(test_data):
    from gsplat.cuda._wrapper import fully_fused_projection_2dgs, isect_tiles

    Ks = test_data["Ks"]
    viewmats = test_data["viewmats"]
    height = test_data["height"]
    width = test_data["width"]
    quats = test_data["quats"]
    scales = test_data["scales"]
    means = test_data["means"]

    C = viewmats.shape[0]
    radii, means2d, depths, ray_transforms, _ = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )

    tile_size = 16
    tile_width = math.ceil(width / float(tile_size))
    tile_height = math.ceil(height / float(tile_size))

    opacities = torch.full_like(depths, 0.8)

    base_tiles, base_isect_ids, base_flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tile_width, tile_height, n_cameras=C
    )
    loose_tiles, loose_isect_ids, loose_flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        tile_width,
        tile_height,
        n_cameras=C,
        opacities=opacities,
        ray_transforms=ray_transforms,
        compact_box=True,
        compact_box_tau2=1e9,
        compact_box_impl="sweep",
    )
    tight_tiles, tight_isect_ids, tight_flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        tile_width,
        tile_height,
        n_cameras=C,
        opacities=opacities,
        ray_transforms=ray_transforms,
        compact_box=True,
        compact_box_tau2=0.0,
        compact_box_impl="sweep",
    )

    torch.testing.assert_close(base_tiles, loose_tiles)
    torch.testing.assert_close(base_isect_ids, loose_isect_ids)
    torch.testing.assert_close(base_flatten_ids, loose_flatten_ids)
    assert tight_tiles.sum() <= base_tiles.sum()
    assert tight_isect_ids.numel() <= base_isect_ids.numel()
    assert tight_flatten_ids.numel() <= base_flatten_ids.numel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_isect_compact_box_2dgs_invalid_ray_fallback(test_data):
    from gsplat.cuda._wrapper import fully_fused_projection_2dgs, isect_tiles

    Ks = test_data["Ks"]
    viewmats = test_data["viewmats"]
    height = test_data["height"]
    width = test_data["width"]
    quats = test_data["quats"]
    scales = test_data["scales"]
    means = test_data["means"]

    C = viewmats.shape[0]
    radii, means2d, depths, ray_transforms, _ = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )
    bad_ray_transforms = torch.zeros_like(ray_transforms)

    tile_size = 16
    tile_width = math.ceil(width / float(tile_size))
    tile_height = math.ceil(height / float(tile_size))

    opacities = torch.full_like(depths, 0.8)

    base_tiles, base_isect_ids, base_flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tile_width, tile_height, n_cameras=C
    )
    fallback_tiles, fallback_isect_ids, fallback_flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        tile_width,
        tile_height,
        n_cameras=C,
        opacities=opacities,
        ray_transforms=bad_ray_transforms,
        compact_box=True,
        compact_box_tau2=9.0,
        compact_box_impl="sweep",
    )

    torch.testing.assert_close(base_tiles, fallback_tiles)
    torch.testing.assert_close(base_isect_ids, fallback_isect_ids)
    torch.testing.assert_close(base_flatten_ids, fallback_flatten_ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_isect_compact_box_2dgs_opacity_sensitive(test_data):
    from gsplat.cuda._wrapper import fully_fused_projection_2dgs, isect_tiles

    Ks = test_data["Ks"]
    viewmats = test_data["viewmats"]
    height = test_data["height"]
    width = test_data["width"]
    quats = test_data["quats"]
    scales = test_data["scales"]
    means = test_data["means"]

    C = viewmats.shape[0]
    radii, means2d, depths, ray_transforms, _ = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )

    tile_size = 16
    tile_width = math.ceil(width / float(tile_size))
    tile_height = math.ceil(height / float(tile_size))

    high_opacity = torch.full_like(depths, 0.8)
    low_opacity = torch.full_like(depths, 1.0 / 255.0)

    high_tiles, high_isect_ids, high_flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        tile_width,
        tile_height,
        n_cameras=C,
        opacities=high_opacity,
        ray_transforms=ray_transforms,
        compact_box=True,
        compact_box_mult=1.0,
        compact_box_impl="sweep",
    )
    low_tiles, low_isect_ids, low_flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        tile_width,
        tile_height,
        n_cameras=C,
        opacities=low_opacity,
        ray_transforms=ray_transforms,
        compact_box=True,
        compact_box_mult=1.0,
        compact_box_impl="sweep",
    )

    assert low_tiles.sum() <= high_tiles.sum()
    assert low_isect_ids.numel() <= high_isect_ids.numel()
    assert low_flatten_ids.numel() <= high_flatten_ids.numel()


def _near_camera_surfels(n: int, seed: int):
    """Surfels close to the camera: many project to huge, unbounded or off-screen
    footprints whose coarse radius box covers the whole image."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = 0.011 + 0.5 * torch.rand(n, generator=g) ** 2
    xy = (torch.rand(n, 2, generator=g) * 2 - 1) * z[:, None] * 1.5
    means = torch.cat([xy, z[:, None]], dim=-1)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    scales = torch.exp(torch.randn(n, 3, generator=g) - 3.5)
    opacities = torch.rand(n, generator=g)
    return means.to(device), quats.to(device), scales.to(device), opacities.to(device)


def _surfel_alpha_oracle(ray_transforms, means2d, opacities, width, height):
    """alpha >= 1/255 of every (surfel, pixel), the per-pixel rule of the
    rasterizer evaluated for all pixels in float64. [N, height, width]"""
    M = ray_transforms.double()
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float64) + 0.5,
        torch.arange(width, device=device, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    p = torch.stack([xs, ys], dim=-1)[None]  # [1, H, W, 2]
    M_u, M_v, M_w = (M[:, None, None, i] for i in range(3))
    h_u = p[..., :1] * M_w - M_u
    h_v = p[..., 1:] * M_w - M_v
    rc = torch.cross(h_u, h_v, dim=-1)
    s2 = (rc[..., 0] ** 2 + rc[..., 1] ** 2) / rc[..., 2] ** 2
    d2 = ((p - means2d.double()[:, None, None]) ** 2).sum(-1)
    weight = torch.minimum(s2, 2.0 * d2)
    alpha = opacities.double()[:, None, None] * torch.exp(-0.5 * weight)
    # a little below 1/255: pixels on the threshold may go either way in float32
    return alpha >= (1.0 / 255.0) * (1 - 1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_isect_compact_box_2dgs_keeps_reached_tiles_without_ellipse(seed: int):
    """Surfels whose 1-sigma circle crosses the camera plane project to a
    hyperbola, so Compact Box has no ellipse for them. Their tiles must still
    cover every pixel they reach inside the coarse radius box, and no more of
    the coarse box than that footprint needs."""
    from gsplat.cuda._wrapper import fully_fused_projection_2dgs, isect_tiles

    width, height, tile_size = 160, 96, 16
    tile_width, tile_height = width // tile_size, height // tile_size
    n = 400
    means, quats, scales, opacities = _near_camera_surfels(n, seed)
    viewmats = torch.eye(4, device=device)[None]
    Ks = torch.tensor(
        [[150.0, 0.0, 80.0], [0.0, 150.0, 48.0], [0.0, 0.0, 1.0]], device=device
    )[None]
    radii, means2d, depths, ray_transforms, _ = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )
    tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        tile_width,
        tile_height,
        n_cameras=1,
        opacities=opacities[None],
        ray_transforms=ray_transforms,
        compact_box=True,
    )
    emitted = torch.zeros(
        n, tile_height * tile_width, dtype=torch.bool, device=device
    )
    emitted[flatten_ids.long(), (isect_ids >> 32).long()] = True

    reached = _surfel_alpha_oracle(
        ray_transforms[0], means2d[0], opacities, width, height
    )
    reached_tiles = (
        reached.reshape(n, tile_height, tile_size, tile_width, tile_size)
        .any(dim=(2, 4))
        .reshape(n, -1)
    )
    r = radii[0].double()[:, None]
    m = means2d[0].double()
    tx = torch.arange(tile_width, device=device)
    ty = torch.arange(tile_height, device=device)
    in_x = (tx[None] >= torch.floor((m[:, :1] - r) / tile_size)) & (
        tx[None] < torch.ceil((m[:, :1] + r) / tile_size)
    )
    in_y = (ty[None] >= torch.floor((m[:, 1:] - r) / tile_size)) & (
        ty[None] < torch.ceil((m[:, 1:] + r) / tile_size)
    )
    in_box = (in_y[:, :, None] & in_x[:, None, :]).reshape(n, -1)
    # S_22 = |M_w.xy|^2 - M_w.z^2 > 0: the projected 1-sigma circle is a hyperbola.
    M_w = ray_transforms[0, :, 2]
    hyperbola = (radii[0] > 0) & ((M_w[:, :2] ** 2).sum(-1) > M_w[:, 2] ** 2)
    assert hyperbola.sum() > 20

    needed = reached_tiles & in_box & hyperbola[:, None]
    assert needed.any()
    assert not (needed & ~emitted).any()
    kept = (emitted & hyperbola[:, None]).sum()
    assert kept < (in_box & hyperbola[:, None]).sum()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_rasterization_2dgs_compact_box_api(test_data):
    from gsplat.rendering import rasterization_2dgs

    means = test_data["means"]
    quats = test_data["quats"]
    scales = test_data["scales"]
    opacities = test_data["opacities"].squeeze(0)
    colors = test_data["colors"].squeeze(0)
    viewmats = test_data["viewmats"]
    Ks = test_data["Ks"]
    width = test_data["width"]
    height = test_data["height"]

    _, _, _, _, _, _, meta_base = rasterization_2dgs(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width,
        height,
        compact_box=False,
    )
    _, _, _, _, _, _, meta_cb = rasterization_2dgs(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width,
        height,
        compact_box=True,
        compact_box_mult=1.0,
        compact_box_impl="sweep",
    )

    assert meta_cb["isect_ids"].numel() <= meta_base["isect_ids"].numel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("sparse_grad", [False, True])
def test_rasterization_2dgs_packed_matches_unpacked(test_data, sparse_grad: bool):
    from gsplat.rendering import rasterization_2dgs

    torch.manual_seed(42)

    base_viewmats, base_Ks = _make_two_camera_inputs(test_data)
    height = test_data["height"]
    width = test_data["width"]
    opacities = test_data["opacities"].squeeze(0)
    colors = test_data["colors"].squeeze(0)

    def render(packed: bool):
        means = test_data["means"].detach().clone().requires_grad_(True)
        quats = test_data["quats"].detach().clone().requires_grad_(True)
        scales = test_data["scales"].detach().clone().requires_grad_(True)
        viewmats = base_viewmats.detach().clone().requires_grad_(True)
        Ks = base_Ks.detach().clone().requires_grad_(True)
        outputs = rasterization_2dgs(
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
            sparse_grad=sparse_grad if packed else False,
        )
        return outputs

    packed_outputs = render(True)
    unpacked_outputs = render(False)

    packed_colors, packed_alphas, packed_normals, *_, packed_meta = packed_outputs
    unpacked_colors, unpacked_alphas, unpacked_normals, *_, unpacked_meta = unpacked_outputs

    torch.testing.assert_close(packed_colors, unpacked_colors, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(packed_alphas, unpacked_alphas, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(packed_normals, unpacked_normals, rtol=1e-4, atol=1e-4)
    assert packed_meta["camera_ids"] is not None
    assert packed_meta["gaussian_ids"] is not None
    assert unpacked_meta["camera_ids"] is None
    assert unpacked_meta["gaussian_ids"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_rasterization_2dgs_distloss_grad_matches_per_camera():
    from gsplat.rendering import rasterization_2dgs

    # The distortion backward reads each pixel's accumulated depth from
    # render_colors; a batch of cameras must give the same gradients as
    # rendering each camera on its own.
    torch.manual_seed(0)
    N, W, H = 512, 64, 48
    means = torch.randn(N, 3, device=device) * torch.tensor([1.0, 0.8, 0.5], device=device)
    means[:, 2] += 4.0
    quats = torch.randn(N, 4, device=device)
    scales = torch.rand(N, 3, device=device) * 0.2 + 0.05
    opacities = torch.rand(N, device=device) * 0.8 + 0.1
    colors = torch.rand(N, 3, device=device)
    viewmats = torch.eye(4, device=device).repeat(2, 1, 1)
    viewmats[1, :3, 3] = torch.tensor([0.2, -0.1, 0.7], device=device)
    Ks = torch.tensor(
        [[60.0, 0.0, W / 2], [0.0, 60.0, H / 2], [0.0, 0.0, 1.0]], device=device
    ).repeat(2, 1, 1)
    v_distort = torch.randn(2, H, W, 1, device=device)

    def grads(cams):
        params = [x.clone().requires_grad_(True) for x in (means, quats, scales, opacities)]
        *_, render_distort, _, _ = rasterization_2dgs(
            *params, colors, viewmats[cams], Ks[cams], W, H,
            render_mode="ED", distloss=True,
        )
        return torch.autograd.grad((render_distort * v_distort[cams]).sum(), params)

    batched = grads([0, 1])
    per_camera = [a + b for a, b in zip(grads([0]), grads([1]))]
    for name, g, _g in zip(("means", "quats", "scales", "opacities"), batched, per_camera):
        torch.testing.assert_close(
            g, _g, rtol=1e-4, atol=1e-5 * float(_g.abs().max()), msg=name
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("render_mode", ["RGB", "D", "ED", "RGB+D", "RGB+ED"])
def test_rasterization_2dgs_distortion_and_median_need_a_depth(
    test_data, render_mode
):
    """The rasterizer reads the last channel as the depth. With
    render_mode="RGB" that is a colour, so the distortion and the median are
    None, in meta too; the depth modes render them, the median being the
    surfels' depth (all at z = 3) wherever one is hit."""
    from gsplat.rendering import rasterization_2dgs

    _, alphas, _, _, distort, median, meta = rasterization_2dgs(
        test_data["means"],
        test_data["quats"],
        test_data["scales"],
        test_data["opacities"].squeeze(0),
        test_data["colors"].squeeze(0),
        test_data["viewmats"],
        test_data["Ks"],
        test_data["width"],
        test_data["height"],
        backgrounds=torch.zeros((1, 3), device=device),
        render_mode=render_mode,
    )
    if render_mode == "RGB":
        assert distort is None and median is None
        assert meta["render_distort"] is None
        for key in META_DEPTHS:
            assert meta[key] is None, key
        return
    assert distort.shape == median.shape == alphas.shape
    assert meta["render_distort"] is distort
    hit = alphas > 0
    assert int(hit.sum()) > 0
    torch.testing.assert_close(median[hit], torch.full_like(median[hit], 3.0))


def _tilted_surfel_scene():
    """One splat tilted about x and y, in front of a camera whose principal
    point is off the image centre."""
    width, height = 64, 48
    means = torch.tensor([[0.12, -0.07, 3.0]], device=device)
    half_x, half_y = math.radians(35.0) / 2, math.radians(20.0) / 2
    qx = torch.tensor([math.cos(half_x), math.sin(half_x), 0.0, 0.0])
    qy = torch.tensor([math.cos(half_y), 0.0, math.sin(half_y), 0.0])
    w1, x1, y1, z1 = qy.tolist()
    w2, x2, y2, z2 = qx.tolist()
    quats = torch.tensor(  # qy * qx, wxyz
        [
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]
        ],
        device=device,
    )
    scales = torch.tensor([[0.35, 0.25, 1.0]], device=device)
    opacities = torch.tensor([0.8], device=device)
    colors = torch.tensor([[0.2, 0.5, 0.7]], device=device)
    viewmats = torch.eye(4, device=device)[None]
    Ks = torch.tensor(
        [[90.0, 0.0, 27.3], [0.0, 80.0, 29.1], [0.0, 0.0, 1.0]], device=device
    )[None]
    return dict(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
    )


def _analytic_hit_depth(scene):
    """Camera Z of each pixel centre's ray on the splat plane:
    dot(n, c) / dot(n, K^-1 [x + 0.5, y + 0.5, 1]) (the CUDA pixel centres)."""
    from gsplat.cuda._torch_impl import _quat_to_rotmat

    R = _quat_to_rotmat(scene["quats"])[0]
    n, c = R[:, 2], scene["means"][0]
    ys, xs = torch.meshgrid(
        torch.arange(scene["height"], device=device, dtype=torch.float32) + 0.5,
        torch.arange(scene["width"], device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    pix = torch.stack((xs, ys, torch.ones_like(xs)), dim=-1)  # [H, W, 3]
    rays = pix @ torch.linalg.inv(scene["Ks"][0]).T
    return (n @ c) / (rays @ n)  # [H, W]


def _render_tilted(scene, render_mode, depth_source, **kwargs):
    from gsplat.rendering import rasterization_2dgs

    extra = 1 if render_mode in ("RGB+D", "RGB+ED") else 0
    return rasterization_2dgs(
        scene["means"],
        scene["quats"],
        scene["scales"],
        scene["opacities"],
        scene["colors"],
        scene["viewmats"],
        scene["Ks"],
        scene["width"],
        scene["height"],
        backgrounds=(
            torch.zeros((1, scene["colors"].shape[-1]), device=device)
            if extra
            else None
        ),
        render_mode=render_mode,
        depth_source=depth_source,
        **kwargs,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("forward", ["pixel", "subtile"])
def test_rasterization_2dgs_intersection_depth_matches_plane(packed, forward):
    scene = _tilted_surfel_scene()
    z_ref = _analytic_hit_depth(scene)
    kw = dict(packed=packed, rasterize_forward=forward)
    outs = _render_tilted(scene, "RGB+ED", "intersection", **kw)
    colors_ed, alphas, normals, _, _, median_i, meta = outs
    colors_d, alphas_d, *_ = _render_tilted(scene, "RGB+D", "intersection", **kw)
    ed, d, alpha = colors_ed[0, ..., -1], colors_d[0, ..., -1], alphas[0, ..., 0]
    median = median_i[0, ..., 0]

    covered = alpha > 0
    assert int(covered.sum()) > 200
    # the depth varies over the splat: the hit depth is not the centre depth
    assert float(z_ref[covered].max() - z_ref[covered].min()) > 0.5
    torch.testing.assert_close(ed[covered], z_ref[covered], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(median[covered], z_ref[covered], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(d, alpha * ed, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(alphas_d, alphas)
    assert bool((d[~covered] == 0).all()) and bool((median[~covered] == 0).all())
    # depth_source only picks what render_colors' depth and render_median
    # show: the other outputs and meta are those of depth_source="center"
    colors_c, alphas_c, normals_c, _, _, median_c, meta_c = _render_tilted(
        scene, "RGB+ED", "center", **kw
    )
    assert torch.equal(colors_ed[..., :3], colors_c[..., :3])
    assert torch.equal(alphas, alphas_c)
    assert torch.equal(normals, normals_c)
    for key in META_DEPTHS:
        assert torch.equal(meta[key], meta_c[key]), key
    assert torch.equal(meta["render_depth_center"], colors_c[..., -1:])
    assert torch.equal(meta["render_depth_intersection"], colors_ed[..., -1:])
    assert torch.equal(meta["render_median_center"], median_c)
    assert torch.equal(meta["render_median_intersection"], median_i)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_rasterization_2dgs_center_depth_unchanged():
    scene = _tilted_surfel_scene()
    colors, alphas, *_, median, _ = _render_tilted(scene, "RGB+ED", "center")
    covered = alphas[0, ..., 0] > 0
    z_c = scene["means"][0, 2].expand(int(covered.sum()))
    # ED is D / alpha
    torch.testing.assert_close(colors[0, ..., -1][covered], z_c, rtol=1e-5, atol=0)
    torch.testing.assert_close(median[0, ..., 0][covered], z_c)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("forward", ["pixel", "subtile"])
def test_rasterize_to_pixels_2dgs_skips_behind_camera_hit(forward):
    """A surfel whose plane the pixel's ray meets behind the camera contributes
    neither output nor gradient.

    The first surfel has alpha from its 3D weight at the only pixel, but its
    plane hit has camera Z -1. A second, front-facing surfel is accepted by
    the low-pass weight and has depth 2, its centre Z, which is also its
    z_hit: the intersection median and depth are its, and their gradient
    reaches its M_w.z only.
    """
    from gsplat.cuda._wrapper import rasterize_to_pixels_2dgs

    means2d = torch.tensor([[[0.0, 0.0], [0.5, 0.5]]], device=device)
    ray_transforms = torch.tensor(
        [
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [4.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]],
            ]
        ],
        device=device,
        requires_grad=True,
    )
    colors = torch.tensor(
        [[[0.1, 0.2, 0.3, 1.0], [0.7, 0.4, 0.2, 2.0]]],
        device=device,
        requires_grad=True,
    )
    opacities = torch.tensor([[0.8, 0.6]], device=device, requires_grad=True)

    def render(rt=ray_transforms):
        return rasterize_to_pixels_2dgs(
            means2d,
            rt,
            colors,
            opacities,
            torch.zeros((1, 2, 3), device=device),
            torch.zeros_like(means2d),
            1,
            1,
            16,
            torch.zeros((1, 1, 1), dtype=torch.int32, device=device),
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            forward=forward,
        )

    out_colors, out_alphas, _, _, median, hit_median, hit_depth = render()
    alpha = torch.tensor(0.6, device=device)
    two = torch.tensor(2.0, device=device)
    torch.testing.assert_close(out_alphas[0, 0, 0, 0], alpha)
    torch.testing.assert_close(
        out_colors[0, 0, 0], alpha * colors[0, 1], rtol=0, atol=0
    )
    torch.testing.assert_close(median[0, 0, 0, 0], two)
    torch.testing.assert_close(hit_median[0, 0, 0, 0], two)
    torch.testing.assert_close(hit_depth[0, 0, 0, 0], alpha * two)

    grad_rt, grad_colors, grad_opacities = torch.autograd.grad(
        out_colors.sum() + out_alphas.sum() + median.sum(),
        (ray_transforms, colors, opacities),
        retain_graph=True,
    )
    for grad in (grad_rt, grad_colors, grad_opacities):
        assert torch.count_nonzero(grad[0, 0]) == 0
    # the second surfel's alpha comes from the low-pass: its gradient reaches
    # means2d, not its ray transform
    assert torch.count_nonzero(grad_colors[0, 1]) > 0
    assert torch.count_nonzero(grad_opacities[0, 1]) > 0

    for out, expected in ((hit_median, 1.0), (hit_depth, alpha)):
        (grad_rt,) = torch.autograd.grad(out.sum(), ray_transforms, retain_graph=True)
        torch.testing.assert_close(
            grad_rt[0, 1, 2, 2], torch.as_tensor(expected).to(grad_rt)
        )
        assert torch.count_nonzero(grad_rt) == 1

    eps = 1e-3
    plus, minus = ray_transforms.detach().clone(), ray_transforms.detach().clone()
    plus[0, 1, 2, 2] += eps
    minus[0, 1, 2, 2] -= eps
    with torch.no_grad():
        fd = (render(rt=plus)[-1].sum() - render(rt=minus)[-1].sum()) / (2 * eps)
    torch.testing.assert_close(grad_rt[0, 1, 2, 2], fd, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("with_background", [False, True])
def test_rasterize_to_pixels_2dgs_distortion_gradient_matches_formula(with_background):
    """For two samples, distortion is 2 w0 w1 (z1 - z0), where
    w0=a0 and w1=(1-a0)a1. Check both its analytic value and gradients.
    The background adds T * bg to the rendered depth channel, which the
    distortion backward must not count as depth: a non-zero depth background
    gives the same value and gradients.
    """
    from gsplat.cuda._wrapper import rasterize_to_pixels_2dgs

    means2d = torch.tensor([[[0.5, 0.5], [0.5, 0.5]]], device=device)
    ray_transforms = torch.tensor(
        [
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]],
            ]
        ],
        device=device,
    )
    colors = torch.tensor([[[0.1, 0.2, 0.3, 2.0], [0.7, 0.4, 0.2, 3.0]]], device=device)
    opacities = torch.tensor([[0.3, 0.4]], device=device)
    normals = torch.zeros((1, 2, 3), device=device)
    densify = torch.zeros_like(means2d)
    offsets = torch.zeros((1, 1, 1), dtype=torch.int32, device=device)
    flatten_ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
    backgrounds = (
        torch.tensor([[0.3, 0.2, 0.1, 5.0]], device=device) if with_background else None
    )

    def distort(opacity, color):
        return rasterize_to_pixels_2dgs(
            means2d,
            ray_transforms,
            color,
            opacity,
            normals,
            densify,
            1,
            1,
            16,
            offsets,
            flatten_ids,
            backgrounds=backgrounds,
            distloss=True,
        )[3].sum()

    opacity = opacities.clone().requires_grad_()
    color = colors.clone().requires_grad_()
    value = distort(opacity, color)
    grad_opacity, grad_color = torch.autograd.grad(value, (opacity, color))
    w0, w1 = 0.3, (1.0 - 0.3) * 0.4
    delta = 3.0 - 2.0
    expected = 2.0 * w0 * w1 * delta
    torch.testing.assert_close(value, torch.tensor(expected, device=device))
    torch.testing.assert_close(
        grad_opacity,
        torch.tensor(
            [[2.0 * 0.4 * (1.0 - 2.0 * 0.3) * delta, 2.0 * 0.3 * (1.0 - 0.3) * delta]],
            device=device,
        ),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        grad_color[..., -1],
        torch.tensor([[-2.0 * w0 * w1, 2.0 * w0 * w1]], device=device),
        rtol=1e-5,
        atol=1e-6,
    )

    for tensor, grad, index, eps in (
        (opacity, grad_opacity, (0, 0), 1e-3),
        (opacity, grad_opacity, (0, 1), 1e-3),
        (color, grad_color, (0, 0, 3), 1e-3),
        (color, grad_color, (0, 1, 3), 1e-3),
    ):
        plus, minus = tensor.detach().clone(), tensor.detach().clone()
        plus[index] += eps
        minus[index] -= eps
        with torch.no_grad():
            if tensor is opacity:
                fd = (distort(plus, colors) - distort(minus, colors)) / (2 * eps)
            else:
                fd = (distort(opacities, plus) - distort(opacities, minus)) / (2 * eps)
        torch.testing.assert_close(grad[index], fd, rtol=1e-3, atol=1e-4)


def _reference_surfel_pixel(
    means2d, ray_transforms, colors, opacities, normals, backgrounds
):
    """The 2DGS per-pixel step for one pixel centre (0.5, 0.5), in plain torch:
    every surfel in order, the alpha rule of surfel_alpha, the hit depth of
    surfel_hit_depth, and the outputs of rasterize_to_pixels_2dgs. Autograd gives
    its gradients, independently of the CUDA backward. The surfels are chosen
    so that none is skipped and the pixel does not saturate."""
    pixel = torch.tensor([0.5, 0.5], dtype=means2d.dtype, device=means2d.device)
    T = torch.ones((), dtype=means2d.dtype, device=means2d.device)
    color = torch.zeros_like(colors[0, 0])
    normal = torch.zeros_like(normals[0, 0])
    hit_depth, distort, accum_w, accum_wz = 0.0, 0.0, 0.0, 0.0
    median, hit_median = 0.0, 0.0
    for i in range(means2d.shape[1]):
        M_u, M_v, M_w = ray_transforms[0, i]
        h_u, h_v = pixel[0] * M_w - M_u, pixel[1] * M_w - M_v
        ray_cross = torch.linalg.cross(h_u, h_v)
        s = ray_cross[:2] / ray_cross[2]
        weight_3d = (s * s).sum()
        d = means2d[0, i] - pixel
        weight_2d = 2.0 * (d * d).sum()  # FILTER_INV_SQUARE
        from_hit = bool(weight_3d <= weight_2d)
        weight = weight_3d if from_hit else weight_2d
        alpha = torch.clamp(opacities[0, i] * torch.exp(-0.5 * weight), max=0.999)
        assert float(alpha.detach()) >= 1.0 / 255.0
        z_hit = s @ M_w[:2] + M_w[2] if from_hit else M_w[2]
        z_center = colors[0, i, -1]
        w = T * alpha
        color = color + w * colors[0, i]
        normal = normal + w * normals[0, i]
        hit_depth = hit_depth + w * z_hit
        # nerfacc's distortion with the accumulated weight and depth before i
        distort = distort + 2.0 * w * (z_center * accum_w - accum_wz)
        accum_w, accum_wz = accum_w + w, accum_wz + w * z_center
        if T > 0.5:
            median, hit_median = z_center, z_hit
        T = T * (1.0 - alpha)
    assert float(T.detach()) > 1e-4
    return (
        color + T * backgrounds[0],
        1.0 - T,
        normal,
        distort,
        median,
        hit_median,
        hit_depth,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("clamped", [False, True])
@pytest.mark.parametrize("forward", ["pixel", "subtile"])
def test_rasterize_to_pixels_2dgs_overlapping_surfels_match_reference(forward, clamped):
    """Three overlapping surfels at one pixel, each with its alpha from the
    ray-splat intersection and a distinct hit depth; the median is the second.
    With clamped, a fourth, opaque surfel behind them is hit at s = (0, 0)
    (M_u.z = M_v.z = M_w.z / 2): its alpha is clamped to MAX_ALPHA, so it has
    no geometry gradient through alpha, but its hit depth still has one,
    through s and M_w.
    Every output (colours with a non-zero background, alpha, normal,
    distortion, both medians and the hit depth) and its gradient with respect
    to means2d, ray_transforms, colours, opacities, normals and backgrounds
    match the torch reference. The back-to-front suffix terms of the alpha gradient,
    including the hit depth's, are non-zero for all surfels but the last."""
    from gsplat.cuda._wrapper import rasterize_to_pixels_2dgs

    n = 4 if clamped else 3
    leaves = dict(
        means2d=torch.tensor([[[6.0, 5.0], [-5.0, 7.0], [8.0, -6.0], [7.0, 7.0]]]),
        ray_transforms=torch.tensor(
            [
                [
                    [[1.0, 0.2, 0.30], [0.1, 0.9, 0.40], [0.20, -0.10, 2.0]],
                    [[1.1, 0.1, 0.70], [0.0, 1.2, 0.20], [-0.15, 0.10, 3.0]],
                    [[0.9, -0.1, 0.55], [0.2, 1.0, 0.95], [0.10, 0.25, 4.0]],
                    [[1.0, 0.1, 2.50], [0.05, 1.1, 2.50], [0.15, -0.05, 5.0]],
                ]
            ]
        ),
        # the last channel is the centre camera Z, M_w.z
        colors=torch.tensor(
            [
                [
                    [0.1, 0.8, 0.3, 2.0],
                    [0.7, 0.4, 0.2, 3.0],
                    [0.5, 0.1, 0.9, 4.0],
                    [0.3, 0.6, 0.2, 5.0],
                ]
            ]
        ),
        opacities=torch.tensor([[0.6, 0.5, 0.7, 0.9995]]),
        normals=torch.tensor(
            [
                [
                    [0.0, 0.6, -0.8],
                    [0.3, 0.0, -0.95],
                    [-0.2, 0.2, -0.96],
                    [0.1, -0.1, -0.99],
                ]
            ]
        ),
        backgrounds=torch.tensor([[0.3, 0.2, 0.1, 5.0]]),
    )
    leaves = {k: v if k == "backgrounds" else v[:, :n] for k, v in leaves.items()}
    g = torch.Generator().manual_seed(3)
    out_weights = [
        torch.rand(shape, generator=g, dtype=torch.float64)
        for shape in ((4,), (), (3,), (), (), (), ())
    ]

    def loss_of(outs):
        outs = [o.reshape(w.shape).double() for o, w in zip(outs, out_weights)]
        return sum((o * w.to(o.device)).sum() for o, w in zip(outs, out_weights))

    cuda_leaves = {k: v.to(device).clone().requires_grad_() for k, v in leaves.items()}
    outs = rasterize_to_pixels_2dgs(
        cuda_leaves["means2d"],
        cuda_leaves["ray_transforms"],
        cuda_leaves["colors"],
        cuda_leaves["opacities"],
        cuda_leaves["normals"],
        torch.zeros((1, n, 2), device=device),
        1,
        1,
        16,
        torch.zeros((1, 1, 1), dtype=torch.int32, device=device),
        torch.arange(n, dtype=torch.int32, device=device),
        backgrounds=cuda_leaves["backgrounds"],
        distloss=True,
        forward=forward,
    )
    grads = torch.autograd.grad(loss_of(outs), list(cuda_leaves.values()))

    ref_leaves = {k: v.double().requires_grad_() for k, v in leaves.items()}
    ref_outs = _reference_surfel_pixel(*ref_leaves.values())
    # means2d only enters the low-pass weight, which sets no alpha here
    ref_grads = torch.autograd.grad(
        loss_of(ref_outs), list(ref_leaves.values()), allow_unused=True
    )
    ref_grads = [
        torch.zeros_like(v) if gr is None else gr
        for v, gr in zip(ref_leaves.values(), ref_grads)
    ]

    for name, o, r in zip(
        (
            "colors",
            "alphas",
            "normals",
            "distort",
            "median",
            "median_intersection",
            "depth_intersection",
        ),
        outs,
        ref_outs,
    ):
        torch.testing.assert_close(
            o.detach().cpu().double().reshape(r.shape),
            r.detach(),
            rtol=1e-5,
            atol=1e-6,
            msg=name,
        )
    assert float(ref_grads[1].abs().max()) > 0
    if clamped:
        # the clamped surfel's ray transform gets a gradient from its hit depth
        # only
        assert float(grads[1][0, 3].abs().max()) > 0
    # The backward starts from T_final = 1 - render_alphas, in float. Behind the
    # clamped surfel T_final is about 4e-4, so its rounding (about 6e-8) is a
    # relative error of about 1.5e-4 in every recovered T; the distortion's
    # alpha gradient, a difference of larger terms, shows it most.
    atol = 2e-4 if clamped else 1e-5
    for name, gr, r in zip(ref_leaves, grads, ref_grads):
        torch.testing.assert_close(
            gr.cpu().double(),
            r,
            rtol=1e-4,
            atol=atol * max(1.0, float(r.abs().max())),
            msg=name,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_rasterization_2dgs_meta_depths_preserve_gradient_paths():
    scene = _tilted_surfel_scene()
    params = [
        scene[name].detach().clone().requires_grad_()
        for name in ("means", "quats", "scales", "Ks")
    ]
    inputs = dict(
        scene, means=params[0], quats=params[1], scales=params[2], Ks=params[3]
    )
    colors_i, _, _, _, _, _, meta_i = _render_tilted(inputs, "RGB+ED", "intersection")
    depth_center_i = meta_i["render_depth_center"]
    depth_hit_i = meta_i["render_depth_intersection"]
    torch.testing.assert_close(depth_hit_i, colors_i[..., -1:])
    grad_center_i = torch.autograd.grad(depth_center_i.sum(), params, retain_graph=True)
    grad_hit_i = torch.autograd.grad(depth_hit_i.sum(), params)

    center_params = [p.detach().clone().requires_grad_() for p in params]
    center_inputs = dict(
        scene,
        means=center_params[0],
        quats=center_params[1],
        scales=center_params[2],
        Ks=center_params[3],
    )
    colors_c, *_ = _render_tilted(center_inputs, "RGB+ED", "center")
    grad_center_c = torch.autograd.grad(colors_c[..., -1:].sum(), center_params)
    for a, b in zip(grad_center_i, grad_center_c):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    assert all(torch.isfinite(g).all() for g in grad_hit_i)


def _edge_on_surfel_scene():
    """One splat seen almost edge-on (normal (sin, 0, cos) with theta = 89.8
    degrees: |cos(normal, ray)| ~ 0.004) at depth 3 in front of an identity
    camera. The screen-space low-pass filter sets its opacity at every pixel it
    covers."""
    theta = math.radians(89.8)
    return dict(
        means=torch.tensor([[0.0, 0.02, 3.0]], device=device),
        quats=torch.tensor(
            [[math.cos(theta / 2), 0.0, math.sin(theta / 2), 0.0]], device=device
        ),
        scales=torch.tensor([[0.3, 0.2, 1.0]], device=device),
        opacities=torch.tensor([0.9], device=device),
        colors=torch.tensor([[0.2, 0.5, 0.7]], device=device),
        viewmats=torch.eye(4, device=device)[None],
        Ks=torch.tensor(
            [[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]], device=device
        )[None],
        width=64,
        height=48,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("forward", ["pixel", "subtile"])
def test_rasterization_2dgs_intersection_depth_edge_on_splat(packed, forward):
    """A splat seen almost edge-on gets its opacity from the screen-space
    low-pass filter, and the pixel rays meet its plane far outside the splat,
    some behind the camera. There z_hit is the centre depth: every depth stays
    within the splat's support, and no hit is skipped, so the opacities are
    those of depth_source="center"."""
    scene = _edge_on_surfel_scene()
    scales = tuple(scene["scales"][0, :2].tolist())
    kw = dict(packed=packed, rasterize_forward=forward)
    colors_i, alphas_i, *_, median_i, _ = _render_tilted(
        scene, "RGB+ED", "intersection", **kw
    )
    colors_c, alphas_c, *_ = _render_tilted(scene, "RGB+ED", "center", **kw)
    covered = alphas_c[0, ..., 0] > 0
    assert int(covered.sum()) > 10
    torch.testing.assert_close(alphas_i, alphas_c)
    torch.testing.assert_close(colors_i[..., :3], colors_c[..., :3])
    # z_hit - z_c = s.x M_w.x + s.y M_w.y with |M_w.x| <= s_u, |M_w.y| <= s_v,
    # and alpha >= 1/255 bounds |s| by sqrt(2 ln(255 opacity)) < 3.4
    bound = 3.4 * math.hypot(*scales)
    for depth in (colors_i[0, ..., -1], median_i[0, ..., 0]):
        assert float((depth[covered] - 3.0).abs().max()) <= bound


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("packed", [False, True])
def test_rasterization_2dgs_intersection_depth_edge_on_splat_grad(packed):
    """Where the low-pass filter sets the opacity, z_hit is the centre's camera
    Z, M_w.z. For the edge-on splat in front
    of an identity camera, ED and the median are means.z at every covered
    pixel, so their gradient with respect to the means is (0, 0, sum of the
    weights): it reaches the means through M_w.z only, not through (u, v)."""
    scene = _edge_on_surfel_scene()
    with torch.no_grad():
        _, alphas, *_ = _render_tilted(scene, "RGB+ED", "intersection")
    covered = alphas[0, ..., 0] > 0
    assert int(covered.sum()) > 10
    g = torch.Generator(device=device).manual_seed(2)
    w = torch.rand((2, *covered.shape), generator=g, device=device) * covered

    means = scene["means"].clone().requires_grad_()
    colors, _, _, _, _, median, _ = _render_tilted(
        dict(scene, means=means), "RGB+ED", "intersection", packed=packed
    )
    loss = (w[0] * colors[0, ..., -1]).sum() + (w[1] * median[0, ..., 0]).sum()
    (grad,) = torch.autograd.grad(loss, means)
    expected = torch.tensor([[0.0, 0.0, float(w.sum())]], device=device)
    torch.testing.assert_close(grad, expected, rtol=1e-4, atol=1e-4 * float(w.sum()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("forward", ["pixel", "subtile"])
def test_rasterization_2dgs_intersection_rgb_mode_has_no_depth_outputs(forward):
    """render_mode="RGB" has no depth output with depth_source="intersection"
    either: the distortion, the median and meta's depths are None, and the
    colours, alphas and normals are those of depth_source="center"."""
    scene = _tilted_surfel_scene()
    kw = dict(rasterize_forward=forward)
    outs_c = _render_tilted(scene, "RGB", "center", **kw)
    outs_i = _render_tilted(scene, "RGB", "intersection", **kw)
    for a, b in zip(outs_c[:3], outs_i[:3]):
        assert torch.equal(a, b)
    _, _, _, surf_normals, distort, median, meta = outs_i
    assert surf_normals is None and distort is None and median is None
    assert meta["render_distort"] is None
    for key in META_DEPTHS:
        assert meta[key] is None, key


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("packed", [False, True])
def test_rasterization_2dgs_intersection_depth_grad_finite_difference(packed):
    """ED, D and the median of one splat over pixels it covers well (the
    contributor and the median stay the same under the perturbation), with
    respect to the splat and the intrinsics. The hit depth depends on fx, fy,
    cx, cy only through (u, v): row M_w of the ray transform does not involve K."""
    scene = _tilted_surfel_scene()
    with torch.no_grad():
        _, alphas, *_ = _render_tilted(scene, "RGB+ED", "intersection")
    mask = alphas[0, ..., 0] > 0.2
    assert int(mask.sum()) > 100
    g = torch.Generator(device=device).manual_seed(0)
    w = torch.rand((3, *mask.shape), generator=g, device=device) * mask

    def loss(means, quats, scales, Ks):
        s = dict(scene, means=means, quats=quats, scales=scales, Ks=Ks)
        colors_ed, _, _, _, _, median, _ = _render_tilted(
            s, "RGB+ED", "intersection", packed=packed
        )
        colors_d, *_ = _render_tilted(s, "RGB+D", "intersection", packed=packed)
        ed, d = colors_ed[0, ..., -1], colors_d[0, ..., -1]
        return (w[0] * ed).sum() + (w[1] * median[0, ..., 0]).sum() + (w[2] * d).sum()

    params = [
        scene[k].clone().requires_grad_() for k in ("means", "quats", "scales", "Ks")
    ]
    grads = torch.autograd.grad(loss(*params), params)
    assert float(grads[3].abs().max()) > 0

    for p, grad, idx, eps in (
        (0, grads[0], [(0, 0), (0, 1), (0, 2)], 2e-3),
        (1, grads[1], [(0, 1), (0, 2), (0, 3)], 2e-3),
        (2, grads[2], [(0, 0), (0, 1)], 2e-3),
        # fx, fy, cx, cy (pixels)
        (3, grads[3], [(0, 0, 0), (0, 1, 1), (0, 0, 2), (0, 1, 2)], 5e-2),
    ):
        for i in idx:
            plus = [t.detach().clone() for t in params]
            minus = [t.detach().clone() for t in params]
            plus[p][i] += eps
            minus[p][i] -= eps
            with torch.no_grad():
                fd = (loss(*plus) - loss(*minus)) / (2 * eps)
            torch.testing.assert_close(
                grad[i], fd, rtol=2e-2, atol=2e-2 * float(grad.abs().max())
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("render_mode", ["RGB+D", "RGB+ED"])
def test_rasterization_2dgs_depth_modes_without_backgrounds(render_mode):
    """backgrounds=None is a zero background in the RGB + depth modes too."""
    from gsplat.rendering import rasterization_2dgs

    scene = _tilted_surfel_scene()

    def render(backgrounds):
        leaves = [
            scene[k].clone().requires_grad_()
            for k in ("means", "quats", "scales", "opacities", "colors")
        ]
        outs = rasterization_2dgs(
            *leaves,
            scene["viewmats"],
            scene["Ks"],
            scene["width"],
            scene["height"],
            backgrounds=backgrounds,
            render_mode=render_mode,
        )
        images = [o for o in outs[:6] if o is not None]
        g = torch.Generator(device=device).manual_seed(0)
        loss = sum(
            (o * torch.rand(o.shape, generator=g, device=device)).sum() for o in images
        )
        return [o.detach() for o in images], torch.autograd.grad(loss, leaves)

    images_none, grads_none = render(None)
    images_zero, grads_zero = render(torch.zeros((1, 3), device=device))
    for a, b in zip(images_none, images_zero):
        torch.testing.assert_close(a, b)
    for a, b in zip(grads_none, grads_zero):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("depth_source", ["center", "intersection"])
def test_rasterization_2dgs_depth_packed_matches_unpacked(test_data, depth_source):
    from gsplat.rendering import rasterization_2dgs

    viewmats, Ks = _make_two_camera_inputs(test_data)
    quats = test_data["quats"].clone()
    quats[:, 1] = 0.3  # tilt the splats: hit and centre depths differ
    C = len(Ks)

    def render(packed):
        leaves = [
            t.detach().clone().requires_grad_()
            for t in (test_data["means"], quats, test_data["scales"])
        ]
        outs = rasterization_2dgs(
            *leaves,
            test_data["opacities"].squeeze(0),
            test_data["colors"].squeeze(0),
            viewmats,
            Ks,
            test_data["width"],
            test_data["height"],
            packed=packed,
            backgrounds=torch.zeros((C, 3), device=device),
            render_mode="RGB+ED",
            distloss=True,
            depth_source=depth_source,
        )
        images = [outs[i] for i in (0, 1, 4, 5)]
        torch.manual_seed(5)
        loss = sum((o * torch.randn_like(o)).sum() for o in images)
        return [o.detach() for o in images], torch.autograd.grad(loss, leaves)

    images_p, grads_p = render(True)
    images_u, grads_u = render(False)
    for a, b in zip(images_p, images_u):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
    for a, b in zip(grads_p, grads_u):
        scale = float(b.abs().max())
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4 * scale)


if __name__ == "__main__":
    test_projection_2dgs(test_data())
    test_rasterize_to_pixels_2dgs(test_data())
    test_fully_fused_projection_packed_2dgs(test_data())
    test_isect_compact_box_2dgs(test_data())
    test_isect_compact_box_2dgs_invalid_ray_fallback(test_data())
    test_isect_compact_box_2dgs_opacity_sensitive(test_data())
    test_rasterization_2dgs_compact_box_api(test_data())
    print("All tests passed.")
