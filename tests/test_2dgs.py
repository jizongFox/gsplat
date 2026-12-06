import inspect
import math

import pytest
import torch

device = torch.device("cuda:0")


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
        # "RGB+D" and "RGB+ED" do not take backgrounds=None
        backgrounds=torch.zeros((1, 3), device=device),
        render_mode=render_mode,
    )
    if render_mode == "RGB":
        assert distort is None and median is None
        assert meta["render_distort"] is None
        return
    assert distort.shape == median.shape == alphas.shape
    assert meta["render_distort"] is distort
    hit = alphas > 0
    assert int(hit.sum()) > 0
    torch.testing.assert_close(median[hit], torch.full_like(median[hit], 3.0))


if __name__ == "__main__":
    test_projection_2dgs(test_data())
    test_rasterize_to_pixels_2dgs(test_data())
    test_fully_fused_projection_packed_2dgs(test_data())
    test_isect_compact_box_2dgs(test_data())
    test_isect_compact_box_2dgs_invalid_ray_fallback(test_data())
    test_isect_compact_box_2dgs_opacity_sensitive(test_data())
    test_rasterization_2dgs_compact_box_api(test_data())
    print("All tests passed.")
