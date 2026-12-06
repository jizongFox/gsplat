#ifndef GSPLAT_RASTER_ALPHA_2DGS_CUH
#define GSPLAT_RASTER_ALPHA_2DGS_CUH

#include "2dgs.cuh"
#include "raster_alpha.cuh"
#include "types.cuh"

namespace gsplat {

// A surfel at a pixel, as surfel_alpha evaluates it: alpha, its camera Z and
// the intermediates the backward differentiates.
template <typename S> struct SurfelAlpha {
    vec3<S> h_u, h_v;      // planes of the pixel's ray in the (u, v) frame
    vec3<S> ray_cross;     // h_u x h_v, the intersection up to scale
    vec2<S> s;             // the intersection (u, v)
    vec2<S> d;             // mean2d - pixel centre
    S gauss;               // exp(-sigma), the Gaussian weight G before the opacity
    S alpha;               // min(MAX_ALPHA, opacity * gauss)
    bool alpha_from_hit;   // the intersection weight, not the low-pass, set alpha
    S z_hit;               // the sample's camera Z (surfel_hit_depth)
};

// Camera Z of a sample. Where the intersection weight gives alpha
// (alpha_from_hit), the ray-splat hit: row M_w of the ray transform maps the
// splat point (s, 1) to the last homogeneous pixel coordinate, its camera Z.
// Where the screen-space low-pass gives alpha (a splat seen edge-on or smaller
// than a pixel), the ray can meet the splat plane far outside the splat, at an
// arbitrary depth, so the centre's Z, M_w.z, is used instead. False where it is
// not finite or not in front of the camera: the pixel's ray then meets the
// splat behind the camera. The roundings are explicit so that every kernel
// computes the same value. Its gradient is surfel_hit_depth_vjp.
template <typename S>
inline __device__ bool surfel_hit_depth(
    const vec2<S> s, const vec3<S> M_w, const bool alpha_from_hit, S &z_hit
) {
    z_hit = alpha_from_hit ? __fmaf_rn(s.x, M_w.x, __fmaf_rn(s.y, M_w.y, M_w.z))
                           : M_w.z;
    return isfinite(z_hit) && z_hit > 0.f;
}

// The per-pixel accept rule of the 2DGS rasterizer, with the thresholds of
// raster_alpha.cuh. The forward kernels blend what it accepts, the backward
// replays it and rasterize_to_indices_in_range_2dgs applies it, so a rule added
// here applies to all of them; out holds alpha, the sample's camera Z and the
// intermediates the backward differentiates.
//
// The weight is the smaller of the ray-splat intersection |s|^2 in the splat's
// (u, v) frame (M_u, M_v, M_w: rows of the ray transform) and the screen-space
// low-pass FILTER_INV_SQUARE |p - mean2d|^2; alpha is clamped to MAX_ALPHA.
// s is the intersection in the (u, v) frame, whichever weight is used.
// Returns false where the surfel is skipped: a ray parallel to the splat
// (ray_cross.z == 0), negative sigma, alpha below ALPHA_THRESHOLD, or a ray that
// meets the splat behind the camera (surfel_hit_depth).
template <typename S>
inline __device__ bool surfel_alpha(
    const vec3<S> xy_opac,
    const vec3<S> M_u,
    const vec3<S> M_v,
    const vec3<S> M_w,
    const S px,
    const S py,
    SurfelAlpha<S> &out
) {
    // homogeneous planes of the pixel's ray in the splat's (u, v) frame; their
    // cross product is the intersection
    out.h_u = px * M_w - M_u;
    out.h_v = py * M_w - M_v;
    // For q = (u, v, 1)^T, dot(h_u, q) = dot(h_v, q) = 0 forms a 2x2
    // system in (u, v). Its determinant h_u.x * h_v.y - h_u.y * h_v.x
    // is ray_cross.z, the homogeneous scale used to recover the hit.
    // The camera-space hit depth is dot(M_w, q) at that solution.
    out.ray_cross = glm::cross(out.h_u, out.h_v);
    if (out.ray_cross.z == 0.0) {
        return false;
    }
    out.s = vec2<S>(
        out.ray_cross.x / out.ray_cross.z, out.ray_cross.y / out.ray_cross.z
    );
    const S gauss_weight_3d = out.s.x * out.s.x + out.s.y * out.s.y;
    out.d = {xy_opac.x - px, xy_opac.y - py};
    const S gauss_weight_2d =
        FILTER_INV_SQUARE * (out.d.x * out.d.x + out.d.y * out.d.y);
    const S gauss_weight = min(gauss_weight_3d, gauss_weight_2d);
    out.alpha_from_hit = gauss_weight_3d <= gauss_weight_2d;
    const S sigma = 0.5f * gauss_weight;
    out.gauss = __expf(-sigma);
    out.alpha = min(MAX_ALPHA, xy_opac.z * out.gauss);
    if (sigma < 0.f || out.alpha < ALPHA_THRESHOLD) {
        return false;
    }
    return surfel_hit_depth<S>(out.s, M_w, out.alpha_from_hit, out.z_hit);
}

// Transmittance after blending a surfel of this alpha.
template <typename S> inline __device__ S surfel_next_T(const S T, const S alpha) {
    return __fmul_rn(T, __fadd_rn(1.0f, -alpha));
}

// Naming: the "hit" (z_hit, hit_depth, hit_median) is the ray-splat
// intersection; the Python API calls these the intersection depth and median.
// "isect" names the tile-Gaussian intersections of isect_tiles (n_isects,
// flatten_ids), as elsewhere in gsplat.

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

// The output planes of the 2DGS forward, [C, image_height, image_width, k]
// each, in the order of the forward op's outputs. distort is nullptr where the
// distortion is not computed.
template <uint32_t COLOR_DIM, typename S> struct SurfelOutputs {
    S *colors;          // [..., COLOR_DIM], background included
    S *alphas;          // [..., 1]
    S *normals;         // [..., 3]
    S *distort;         // [..., 1]
    S *median;          // [..., 1]: the median surfel's centre depth
    int32_t *last_ids;  // [...]: the last blended entry of flatten_ids
    int32_t *median_ids; // [...]: the median's entry of flatten_ids
    S *hit_median;      // [..., 1]: the median surfel's z_hit
    S *hit_depth;       // [..., 1]: sum(T_i alpha_i z_hit_i)

    // The planes of one camera.
    inline __device__ SurfelOutputs for_camera(
        const int64_t camera_id, const int64_t pixels
    ) const {
        SurfelOutputs out = *this;
        const int64_t first = camera_id * pixels;
        out.colors += first * COLOR_DIM;
        out.alphas += first;
        out.normals += first * 3;
        if (distort != nullptr) {
            out.distort += first;
        }
        out.median += first;
        out.last_ids += first;
        out.median_ids += first;
        out.hit_median += first;
        out.hit_depth += first;
        return out;
    }

    // A pixel no surfel reaches (a masked-out tile) gets the values of an
    // empty pixel: the background colour (0 without backgrounds) and 0 in
    // every other plane.
    inline __device__ void write_empty(
        const int32_t pix_id, const S *__restrict__ backgrounds
    ) const {
        for (uint32_t k = 0; k < COLOR_DIM; ++k) {
            colors[pix_id * COLOR_DIM + k] =
                backgrounds == nullptr ? 0.0f : backgrounds[k];
        }
        alphas[pix_id] = 0.0f;
        for (uint32_t k = 0; k < 3; ++k) {
            normals[pix_id * 3 + k] = 0.0f;
        }
        if (distort != nullptr) {
            distort[pix_id] = 0.0f;
        }
        median[pix_id] = 0.0f;
        last_ids[pix_id] = 0;
        median_ids[pix_id] = 0;
        hit_median[pix_id] = 0.0f;
        hit_depth[pix_id] = 0.0f;
    }
};

// One pixel of the 2DGS forward: the front-to-back blend of the surfels that
// surfel_alpha accepts, shared by the default and the subtile kernels. Every
// rounding is explicit: the depth times the blending weight appears in both
// the colour and the distortion sums, and leaving it to the compiler lets it
// fuse one and reuse the other differently per kernel. The two kernels
// therefore agree bit for bit. Both depths are rendered: the last colour
// channel is the centre depth that the distortion and the median read, and
// z_hit gives the hit-depth sum and the hit median.
template <uint32_t COLOR_DIM, typename S> struct SurfelPixel {
    S T = 1.0f;                  // transmittance in front of the next surfel
    S color[COLOR_DIM] = {};     // sum(w_i c_i), w_i = T_i alpha_i
    S normal[3] = {};            // sum(w_i n_i)
    S distort = 0.f;             // the nerfacc distortion of the centre depths
    S weighted_depth_sum = 0.f;  // sum(w_i z_i) of the centre depths, for it
    S hit_depth_sum = 0.f;       // sum(w_i z_hit_i)
    S median_depth = 0.f;        // the median surfel's centre depth
    S hit_median = 0.f;          // and its z_hit
    uint32_t median_idx = 0;     // its entry of flatten_ids
    uint32_t last_idx = 0;       // the last blended entry of flatten_ids

    // Blends an accepted surfel (alpha and z_hit from surfel_alpha; c and n its
    // colours and normal; isect_idx its entry of flatten_ids). Returns false,
    // blending nothing, where it would bring T to TRANSMITTANCE_THRESHOLD or
    // below: the pixel is then done (exclusive).
    inline __device__ bool blend(
        const S alpha,
        const S z_hit,
        const S *__restrict__ c,
        const S *__restrict__ n,
        const bool with_distort,
        const uint32_t isect_idx
    ) {
        const S next_T = surfel_next_T(T, alpha);
        if (next_T <= TRANSMITTANCE_THRESHOLD) {
            return false;
        }
        const S weight = __fmul_rn(T, alpha);
#pragma unroll
        for (uint32_t k = 0; k < COLOR_DIM; ++k) {
            color[k] = __fmaf_rn(weight, c[k], color[k]);
        }
        hit_depth_sum = __fmaf_rn(weight, z_hit, hit_depth_sum);
#pragma unroll
        for (uint32_t k = 0; k < 3; ++k) {
            normal[k] = __fmaf_rn(weight, n[k], normal[k]);
        }
        // the distortion is defined on the centre depths: their order along
        // the ray is the sort order, which hit depths need not follow
        const S depth = c[COLOR_DIM - 1];
        if (with_distort) {
            // nerfacc: loss_bi_0 = weights * t_mids * exclusive_sum(weights),
            // loss_bi_1 = weights * exclusive_sum(weights * t_mids)
            const S weight_depth = __fmul_rn(weight, depth);
            const S distort_bi_1 = __fmul_rn(weighted_depth_sum, weight);
            const S diff =
                __fmaf_rn(weight_depth, __fadd_rn(1.0f, -T), -distort_bi_1);
            distort = __fmaf_rn(diff, 2.0f, distort);
            weighted_depth_sum = __fadd_rn(weighted_depth_sum, weight_depth);
        }
        // median depth: the surfel that brings the accumulated opacity over 0.5
        if (T > 0.5f) {
            median_depth = depth;
            hit_median = z_hit;
            median_idx = isect_idx;
        }
        last_idx = isect_idx;
        T = next_T;
        return true;
    }

    // Writes the pixel to the planes of its camera; T is then the transmittance
    // behind the last blended surfel.
    inline __device__ void write(
        const SurfelOutputs<COLOR_DIM, S> &out,
        const int32_t pix_id,
        const S *__restrict__ backgrounds
    ) const {
        out.alphas[pix_id] = 1.0f - T;
#pragma unroll
        for (uint32_t k = 0; k < COLOR_DIM; ++k) {
            out.colors[pix_id * COLOR_DIM + k] =
                backgrounds == nullptr ? color[k]
                                       : __fmaf_rn(T, backgrounds[k], color[k]);
        }
#pragma unroll
        for (uint32_t k = 0; k < 3; ++k) {
            out.normals[pix_id * 3 + k] = normal[k];
        }
        out.last_ids[pix_id] = static_cast<int32_t>(last_idx);
        if (out.distort != nullptr) {
            out.distort[pix_id] = distort;
        }
        out.median[pix_id] = median_depth;
        out.median_ids[pix_id] = static_cast<int32_t>(median_idx);
        out.hit_median[pix_id] = hit_median;
        out.hit_depth[pix_id] = hit_depth_sum;
    }
};

} // namespace gsplat

#endif // GSPLAT_RASTER_ALPHA_2DGS_CUH
