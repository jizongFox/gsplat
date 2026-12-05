"""Shared compiled color-channel sizes used by the 3DGS and 2DGS rasterizers."""

import pytest
import torch


device = torch.device("cuda:0")
SUPPORTED_CHANNELS = (*range(1, 10), 16, 32, 64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_python_padding_uses_the_compiled_channel_sizes():
    from gsplat.cuda._wrapper import _pad_raster_channels, _raster_supported_channels

    assert _raster_supported_channels() == SUPPORTED_CHANNELS

    for channels in range(1, 65):
        padded_channels = next(size for size in SUPPORTED_CHANNELS if size >= channels)
        pad = padded_channels - channels
        colors = torch.arange(channels, device=device).reshape(1, 1, channels)
        backgrounds = torch.arange(channels, device=device).reshape(1, channels)

        for pad_at_front in (False, True):
            padded_colors, padded_backgrounds, actual_pad = _pad_raster_channels(
                colors, backgrounds, pad_at_front=pad_at_front
            )
            assert actual_pad == pad
            assert padded_colors.shape[-1] == padded_channels
            assert padded_backgrounds.shape[-1] == padded_channels
            if pad_at_front:
                assert torch.equal(padded_colors[..., pad:], colors)
                assert torch.equal(padded_backgrounds[..., pad:], backgrounds)
                assert torch.count_nonzero(padded_colors[..., :pad]) == 0
                assert torch.count_nonzero(padded_backgrounds[..., :pad]) == 0
            else:
                assert torch.equal(padded_colors[..., :channels], colors)
                assert torch.equal(padded_backgrounds[..., :channels], backgrounds)
                assert torch.count_nonzero(padded_colors[..., channels:]) == 0
                assert torch.count_nonzero(padded_backgrounds[..., channels:]) == 0


def _three_splats_3dgs(colors, backgrounds):
    """Three overlapping Gaussians in one 16x16 tile."""
    from gsplat.cuda._wrapper import rasterize_to_pixels

    image, alphas = rasterize_to_pixels(
        torch.tensor([[[5.0, 5.0], [8.0, 9.0], [11.0, 6.0]]], device=device),
        torch.tensor([[[0.05, 0.0, 0.05]]], device=device).repeat(1, 3, 1),
        colors,
        torch.tensor([[0.6, 0.5, 0.4]], device=device),
        16,
        16,
        16,
        torch.zeros((1, 1, 1), dtype=torch.int32, device=device),
        torch.arange(3, dtype=torch.int32, device=device),
        backgrounds=backgrounds,
    )
    return {"colors": image, "alphas": alphas}


def _three_splats_2dgs(colors, backgrounds):
    """Three overlapping fronto-parallel surfels in one 16x16 tile: centre
    (cx, cy), camera depth z, 4 pixels per unit of (u, v)."""
    from gsplat.cuda._wrapper import rasterize_to_pixels_2dgs

    means2d = torch.tensor([[[5.0, 5.0], [8.0, 9.0], [11.0, 6.0]]], device=device)
    depths = torch.tensor([2.0, 3.0, 4.0], device=device)
    ray_transforms = torch.zeros((1, 3, 3, 3), device=device)
    ray_transforms[0, :, 0, 0] = 4.0 * depths
    ray_transforms[0, :, 1, 1] = 4.0 * depths
    ray_transforms[0, :, :2, 2] = means2d[0] * depths[:, None]
    ray_transforms[0, :, 2, 2] = depths
    names = ("colors", "alphas", "normals", "distort", "median")
    outs = rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        colors,
        torch.tensor([[0.6, 0.5, 0.4]], device=device),
        torch.tensor([[[0.0, 0.6, -0.8], [0.6, 0.0, -0.8], [0.0, 0.0, -1.0]]]).to(
            device
        ),
        torch.zeros_like(means2d),
        16,
        16,
        16,
        torch.zeros((1, 1, 1), dtype=torch.int32, device=device),
        torch.arange(3, dtype=torch.int32, device=device),
        backgrounds=backgrounds,
        distloss=True,
    )
    return dict(zip(names, outs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("render", [_three_splats_3dgs, _three_splats_2dgs])
def test_every_channel_count_matches_single_channel_renders(render):
    """Blending is per channel, so n channels render as n one-channel renders
    (1 is a compiled size, never padded), whatever the padding. The outputs
    that are not colours (2DGS: the distortion and the median read the last
    channel as the depth) are those of the last channel's own render. The
    gradients with respect to the colours and the backgrounds follow."""
    g = torch.Generator(device=device).manual_seed(0)
    colors = torch.rand((1, 3, 64), generator=g, device=device) + 0.5
    backgrounds = torch.rand((1, 64), generator=g, device=device)
    weights = torch.rand((1, 16, 16, 64), generator=g, device=device)
    other_weights = torch.rand((1, 16, 16, 1), generator=g, device=device)

    def run(channels):
        """Outputs, and the gradients of a loss of the colours alone and of
        every output."""
        c = colors[..., channels].clone().requires_grad_()
        b = backgrounds[..., channels].clone().requires_grad_()
        outs = render(c, b)
        color_loss = (outs["colors"] * weights[..., channels]).sum()
        loss = color_loss + sum(
            (out * other_weights).sum()
            for name, out in outs.items()
            if name in ("distort", "median")
        )
        color_grads = torch.autograd.grad(color_loss, (c, b), retain_graph=True)
        grads = torch.autograd.grad(loss, (c, b))
        return {k: v.detach() for k, v in outs.items()}, color_grads, grads

    singles = [run(slice(k, k + 1)) for k in range(64)]
    close = dict(rtol=1e-5, atol=1e-6)
    for n in range(1, 65):
        outs, _, grads = run(slice(0, n))
        torch.testing.assert_close(
            outs["colors"],
            torch.cat([singles[k][0]["colors"] for k in range(n)], dim=-1),
            **close,
        )
        for name, expected in singles[n - 1][0].items():
            if name != "colors":
                torch.testing.assert_close(outs[name], expected, **close)
        # the last channel also carries the distortion and median gradients
        for i in range(2):
            expected = [singles[k][1][i] for k in range(n - 1)] + [singles[n - 1][2][i]]
            torch.testing.assert_close(grads[i], torch.cat(expected, dim=-1), **close)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
def test_both_rasterizers_reject_more_than_64_channels():
    from gsplat.cuda._wrapper import rasterize_to_pixels, rasterize_to_pixels_2dgs

    colors = torch.zeros((1, 1, 65), device=device)
    opacities = torch.ones((1, 1), device=device)
    offsets = torch.zeros((1, 1, 1), dtype=torch.int32, device=device)
    flatten_ids = torch.empty((0,), dtype=torch.int32, device=device)

    with pytest.raises(ValueError, match="Unsupported number of color channels: 65"):
        rasterize_to_pixels(
            torch.zeros((1, 1, 2), device=device),
            torch.zeros((1, 1, 3), device=device),
            colors,
            opacities,
            1,
            1,
            16,
            offsets,
            flatten_ids,
        )

    with pytest.raises(ValueError, match="Unsupported number of color channels: 65"):
        rasterize_to_pixels_2dgs(
            torch.zeros((1, 1, 2), device=device),
            torch.zeros((1, 1, 3, 3), device=device),
            colors,
            opacities,
            torch.zeros((1, 1, 3), device=device),
            torch.zeros((1, 1, 2), device=device),
            1,
            1,
            16,
            offsets,
            flatten_ids,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("channels", [64, 65])
def test_rasterization_enforces_the_64_channel_limit(channels):
    from gsplat.rendering import rasterization

    args = (
        torch.tensor([[0.0, 0.0, 3.0]], device=device),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device),
        torch.full((1, 3), 0.1, device=device),
        torch.full((1,), 0.5, device=device),
        torch.zeros((1, channels), device=device),
        torch.eye(4, device=device)[None],
        torch.tensor(
            [[[8.0, 0.0, 4.0], [0.0, 8.0, 4.0], [0.0, 0.0, 1.0]]],
            device=device,
        ),
    )
    if channels == 65:
        with pytest.raises(ValueError, match="maximum is 64"):
            rasterization(*args, 8, 8, channel_chunk=32)
    else:
        rendered, _, _ = rasterization(*args, 8, 8, channel_chunk=32)
        assert rendered.shape == (1, 8, 8, channels)
