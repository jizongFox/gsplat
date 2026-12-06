#ifndef GSPLAT_RASTER_ALPHA_CUH
#define GSPLAT_RASTER_ALPHA_CUH

#include "types.cuh"

namespace gsplat {

// Per-pixel blending thresholds of the 3DGS and 2DGS rasterizers, and the 3DGS
// per-pixel alpha (2DGS: surfel_alpha in raster_alpha_2dgs.cuh). A kernel that
// replays the forward's blending must accept, clamp and stop exactly as the
// forward does: the backward divides each accepted alpha back out of the
// forward's final T, and rasterize_to_indices_in_range lists the pairs the
// forward blends. The forward kernels call gaussian_alpha / surfel_alpha; the
// backward and indices kernels repeat that arithmetic inline and must change
// with it. The PyTorch references mirror MAX_ALPHA in _torch_impl.py, and the
// Compact Box bound in isect_tiles.cu uses the 1 / 255 threshold too.

// alpha is clamped to MAX_ALPHA
constexpr float MAX_ALPHA = 0.999f;
// a Gaussian is skipped at a pixel where alpha < ALPHA_THRESHOLD = 1 / 255;
// subtile_mask and subtile_mask_2dgs test opacity * ALPHA_THRESHOLD_INV >= 1
constexpr float ALPHA_THRESHOLD_INV = 255.f;
constexpr float ALPHA_THRESHOLD = 1.f / ALPHA_THRESHOLD_INV;
// a pixel is done before the Gaussian that would bring T to or below this.
// A float on purpose: a double costs FP64 instructions per accepted Gaussian.
// 1e-4f is the largest float <= 1e-4, so for a float next_T,
// `next_T <= TRANSMITTANCE_THRESHOLD` holds exactly when next_T <= 1e-4.
constexpr float TRANSMITTANCE_THRESHOLD = 1e-4f;

// Alpha of a Gaussian (conic; mean and opacity in xy_opac) at the pixel centre
// (px, py), clamped to MAX_ALPHA. Returns false where the Gaussian is skipped:
// negative sigma, or alpha below ALPHA_THRESHOLD.
template <typename S>
inline __device__ bool gaussian_alpha(
    const vec3<S> conic, const vec3<S> xy_opac, const S px, const S py, S &alpha
) {
    const vec2<S> delta = {xy_opac.x - px, xy_opac.y - py};
    const S sigma =
        0.5f * (conic.x * delta.x * delta.x + conic.z * delta.y * delta.y) +
        conic.y * delta.x * delta.y;
    alpha = min(MAX_ALPHA, xy_opac.z * __expf(-sigma));
    return !(sigma < 0.f || alpha < ALPHA_THRESHOLD);
}

} // namespace gsplat

#endif // GSPLAT_RASTER_ALPHA_CUH
