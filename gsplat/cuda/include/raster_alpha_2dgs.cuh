#ifndef GSPLAT_RASTER_ALPHA_2DGS_CUH
#define GSPLAT_RASTER_ALPHA_2DGS_CUH

#include "2dgs.cuh"
#include "raster_alpha.cuh"
#include "types.cuh"

namespace gsplat {

// Per-pixel alpha of the 2DGS pixel rasterizer, shared by the forward kernels in
// rasterize_to_pixels_2dgs_fwd.cu (default and subtile), with the thresholds of
// raster_alpha.cuh. The backward in rasterize_to_pixels_2dgs_bwd.cu repeats it.
//
// The weight is the smaller of the ray-splat intersection |s|^2 in the splat's
// (u, v) frame (M_u, M_v, M_w: rows of the ray transform) and the screen-space
// low-pass FILTER_INV_SQUARE |p - mean2d|^2; alpha is clamped to MAX_ALPHA.
// s is the intersection in the (u, v) frame, whichever weight is used;
// alpha_from_hit tells whether alpha came from the intersection weight (not
// the low-pass). Returns false where the surfel is skipped: a ray parallel to
// the splat (ray_cross.z == 0), negative sigma, or alpha below ALPHA_THRESHOLD.
template <typename S>
inline __device__ bool surfel_alpha(
    const vec3<S> xy_opac,
    const vec3<S> M_u,
    const vec3<S> M_v,
    const vec3<S> M_w,
    const S px,
    const S py,
    S &alpha,
    vec2<S> &s,
    bool &alpha_from_hit
) {
    // homogeneous planes of the pixel's ray in the splat's (u, v) frame; their
    // cross product is the intersection
    const vec3<S> h_u = px * M_w - M_u;
    const vec3<S> h_v = py * M_w - M_v;
    // For q = (u, v, 1)^T, dot(h_u, q) = dot(h_v, q) = 0 forms a 2x2
    // system in (u, v). Its determinant h_u.x * h_v.y - h_u.y * h_v.x
    // is ray_cross.z, the homogeneous scale used to recover the hit.
    // The camera-space hit depth is dot(M_w, q) at that solution.
    const vec3<S> ray_cross = glm::cross(h_u, h_v);
    if (ray_cross.z == 0.0) {
        return false;
    }
    s = vec2<S>(ray_cross.x / ray_cross.z, ray_cross.y / ray_cross.z);
    const S gauss_weight_3d = s.x * s.x + s.y * s.y;
    const vec2<S> d = {xy_opac.x - px, xy_opac.y - py};
    const S gauss_weight_2d = FILTER_INV_SQUARE * (d.x * d.x + d.y * d.y);
    const S gauss_weight = min(gauss_weight_3d, gauss_weight_2d);
    alpha_from_hit = gauss_weight_3d <= gauss_weight_2d;
    const S sigma = 0.5f * gauss_weight;
    alpha = min(MAX_ALPHA, xy_opac.z * __expf(-sigma));
    return !(sigma < 0.f || alpha < ALPHA_THRESHOLD);
}

// Transmittance after blending a surfel of this alpha.
template <typename S> inline __device__ S surfel_next_T(const S T, const S alpha) {
    return __fmul_rn(T, __fadd_rn(1.0f, -alpha));
}

// Which depth the 2DGS rasterizer blends (rasterize_to_pixels_2dgs's
// depth_source) is the template parameter INTERSECTION of the forward and
// backward kernels, so that the default centre mode compiles without the
// intersection code: a runtime flag or channel index in the per-surfel loops
// costs instructions, registers and, from 32 channels, stack memory.
// The last colour channel, COLOR_DIM - 1, holds the surfel centre's camera Z
// (rasterize_to_pixels_2dgs moves the depth there): the distortion always
// reads it, and so does the median in the centre mode. With INTERSECTION the
// median takes the hit depth (surfel_hit_depth), surfels without a usable one
// are skipped, and with replace_depth_channel the hit depth replaces the last
// channel in the composited colours (is_hit_depth_channel). The depth rules of
// the intersection mode are all here; the kernels only call these helpers.

// Camera Z the intersection mode blends. Where the intersection weight gave
// alpha (alpha_from_hit), the ray-splat hit: row M_w of the ray transform maps
// the splat point (s, 1) to the last homogeneous pixel coordinate, its camera
// Z. Where the screen-space low-pass gave alpha (a splat seen edge-on or
// smaller than a pixel), the ray can meet the splat plane far outside the
// splat, at an arbitrary depth, so the centre's Z, M_w.z, is used instead, as
// in 2DGS. False where it is no usable depth (not finite or not in front of the
// camera). The roundings are explicit so that every kernel computes the same
// value. Its gradient is surfel_hit_depth_vjp.
template <typename S>
inline __device__ bool surfel_hit_depth(
    const vec2<S> s, const vec3<S> M_w, const bool alpha_from_hit, S &z_hit
) {
    z_hit = alpha_from_hit ? __fmaf_rn(s.x, M_w.x, __fmaf_rn(s.y, M_w.y, M_w.z))
                           : M_w.z;
    return isfinite(z_hit) && z_hit > 0.f;
}

// Adds the gradient v_z_hit of surfel_hit_depth's z_hit to the gradients of the
// intersection s and of the row M_w: s.x * M_w.x + s.y * M_w.y + M_w.z where
// alpha came from the hit, M_w.z otherwise.
template <typename S>
inline __device__ void surfel_hit_depth_vjp(
    const vec2<S> s,
    const vec3<S> M_w,
    const bool alpha_from_hit,
    const S v_z_hit,
    vec2<S> &v_s,
    vec3<S> &v_M_w
) {
    if (alpha_from_hit) {
        v_s.x += v_z_hit * M_w.x;
        v_s.y += v_z_hit * M_w.y;
        v_M_w += vec3<S>(v_z_hit * s.x, v_z_hit * s.y, v_z_hit);
    } else {
        v_M_w.z += v_z_hit;
    }
}

// The per-pixel step of the forward kernels: alpha (surfel_alpha) and, in the
// intersection mode, the depth to blend (surfel_hit_depth). False where the
// surfel is skipped at this pixel.
template <typename S, bool INTERSECTION>
inline __device__ bool surfel_sample(
    const vec3<S> xy_opac,
    const vec3<S> M_u,
    const vec3<S> M_v,
    const vec3<S> M_w,
    const S px,
    const S py,
    S &alpha,
    S &z_hit
) {
    vec2<S> s;
    bool alpha_from_hit;
    if (!surfel_alpha<S>(xy_opac, M_u, M_v, M_w, px, py, alpha, s, alpha_from_hit)) {
        return false;
    }
    z_hit = 0.f;
    if constexpr (INTERSECTION) {
        return surfel_hit_depth<S>(s, M_w, alpha_from_hit, z_hit);
    }
    return true;
}

// Whether colour channel k carries the hit depth instead of the surfel's value
// in the composited colours: the last channel, with replace_depth_channel, in
// the intersection mode. Constant per unrolled k.
template <uint32_t COLOR_DIM, bool INTERSECTION>
inline __device__ bool is_hit_depth_channel(
    const uint32_t k, const bool replace_depth_channel
) {
    return INTERSECTION && k == COLOR_DIM - 1 && replace_depth_channel;
}

// One blending step for an accepted surfel: colours, normals, distortion and
// median depth. Every rounding is explicit: the depth times the blending
// weight appears in both the colour and the distortion sums, and leaving it
// to the compiler lets it fuse one and reuse the other differently per
// kernel. The kernels sharing this step therefore agree bit for bit.
// replace_depth_channel and z_hit are read in the intersection mode only.
template <uint32_t COLOR_DIM, typename S, bool INTERSECTION>
inline __device__ void surfel_blend(
    const S alpha,
    const S T,
    const S *__restrict__ c,
    const S *__restrict__ n,
    S (&pix_out)[COLOR_DIM],
    S (&normal_out)[3],
    const bool with_distort,
    S &distort,
    S &accum_vis_depth,
    S &median_depth,
    uint32_t &median_idx,
    const uint32_t isect_idx,
    const bool replace_depth_channel,
    const S z_hit
) {
    const S vis = __fmul_rn(T, alpha);
#pragma unroll
    for (uint32_t k = 0; k < COLOR_DIM; ++k) {
        const S ck =
            is_hit_depth_channel<COLOR_DIM, INTERSECTION>(k, replace_depth_channel)
                ? z_hit
                : c[k];
        pix_out[k] = __fmaf_rn(vis, ck, pix_out[k]);
    }
#pragma unroll
    for (uint32_t k = 0; k < 3; ++k) {
        normal_out[k] = __fmaf_rn(vis, n[k], normal_out[k]);
    }
    // the distortion is defined on the centre depths: their order along the
    // ray is the sort order, which hit depths need not follow
    const S depth = c[COLOR_DIM - 1];
    if (with_distort) {
        // nerfacc: loss_bi_0 = weights * t_mids * exclusive_sum(weights),
        // loss_bi_1 = weights * exclusive_sum(weights * t_mids)
        const S vis_depth = __fmul_rn(vis, depth);
        const S distort_bi_1 = __fmul_rn(accum_vis_depth, vis);
        const S diff = __fmaf_rn(vis_depth, __fadd_rn(1.0f, -T), -distort_bi_1);
        distort = __fmaf_rn(diff, 2.0f, distort);
        accum_vis_depth = __fadd_rn(accum_vis_depth, vis_depth);
    }
    // median depth: the surfel that brings the accumulated opacity over 0.5
    if (T > 0.5f) {
        median_depth = INTERSECTION ? z_hit : depth;
        median_idx = isect_idx;
    }
}

// Outputs of a pixel no surfel reaches (a masked-out tile): the background
// colour (0 without backgrounds), alpha 0, normal 0, distortion 0, median depth
// 0, centre-depth moment 0 (intersection mode), last_ids 0 and median_ids 0,
// the values an unmasked empty pixel gets.
template <uint32_t COLOR_DIM, typename S>
inline __device__ void write_empty_surfel_pixel(
    const int32_t pix_id,
    const S *__restrict__ backgrounds,
    S *__restrict__ render_colors,
    S *__restrict__ render_alphas,
    S *__restrict__ render_normals,
    S *__restrict__ render_distort,
    S *__restrict__ render_median,
    S *__restrict__ center_depth_moment,
    int32_t *__restrict__ last_ids,
    int32_t *__restrict__ median_ids
) {
    for (uint32_t k = 0; k < COLOR_DIM; ++k) {
        render_colors[pix_id * COLOR_DIM + k] =
            backgrounds == nullptr ? 0.0f : backgrounds[k];
    }
    render_alphas[pix_id] = 0.0f;
    for (uint32_t k = 0; k < 3; ++k) {
        render_normals[pix_id * 3 + k] = 0.0f;
    }
    if (render_distort != nullptr) {
        render_distort[pix_id] = 0.0f;
    }
    render_median[pix_id] = 0.0f;
    if (center_depth_moment != nullptr) {
        center_depth_moment[pix_id] = 0.0f;
    }
    last_ids[pix_id] = 0;
    median_ids[pix_id] = 0;
}

} // namespace gsplat

#endif // GSPLAT_RASTER_ALPHA_2DGS_CUH
