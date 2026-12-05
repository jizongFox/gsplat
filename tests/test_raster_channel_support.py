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
