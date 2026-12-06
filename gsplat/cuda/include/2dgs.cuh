#ifndef GSPLAT_CUDA_2DGS_CUH
#define GSPLAT_CUDA_2DGS_CUH

#include "types.cuh"
#include "helpers.cuh"
#include "quat.cuh"

#define FILTER_INV_SQUARE 2.0f

namespace gsplat {

// Centre of the projected 1-sigma footprint of a surfel whose ray transform M
// has rows M_u, M_v, M_w: (S_02, S_12) / S_22 with the dual conic
// S = M diag(1, 1, -1) M^T; see fully_fused_projection_2dgs_fwd.cu. The
// projection kernels cull with it and output it as means2d; surfel_center_vjp
// below is its VJP. Requires S_22 != 0.
template <typename T>
inline __device__ vec2<T>
surfel_center(const vec3<T> M_u, const vec3<T> M_v, const vec3<T> M_w) {
    const vec3<T> dual_conic_diag = vec3<T>(1.0f, 1.0f, -1.0f);
    const vec3<T> f = (1 / sum(dual_conic_diag * M_w * M_w)) * dual_conic_diag;
    return vec2<T>(sum(f * M_u * M_w), sum(f * M_v * M_w));
}

// VJP of the splat-centre outputs that the projection derives from the ray
// transform M (row-major rows M_u, M_v, M_w; see fully_fused_projection_2dgs_fwd.cu):
//   means2d = (S_02, S_12) / S_22 with the dual conic S = M diag(1, 1, -1) M^T,
//   depths  = M_w.z (camera z of the splat centre; K's last row is (0, 0, 1)).
// Adds dL/dM to v_ray_transforms[i][j] (row i, column j).
template <typename T>
inline __device__ void surfel_center_vjp(
    const T *ray_transforms,
    const T v_mean2d_x,
    const T v_mean2d_y,
    const T v_depth,
    mat3<T> &v_ray_transforms
) {
    v_ray_transforms[2][2] += v_depth;
    if (v_mean2d_x != 0 || v_mean2d_y != 0) {
        // ray_transforms[6..8] is row M_w.
        const T S_22 = ray_transforms[6] * ray_transforms[6] + ray_transforms[7] * ray_transforms[7] -
                       ray_transforms[8] * ray_transforms[8];
        const T f = 1 / (S_22);
        const T dpx_dT00 = f * ray_transforms[6];
        const T dpx_dT01 = f * ray_transforms[7];
        const T dpx_dT02 = -f * ray_transforms[8];
        const T dpy_dT10 = f * ray_transforms[6];
        const T dpy_dT11 = f * ray_transforms[7];
        const T dpy_dT12 = -f * ray_transforms[8];
        // Row M_w enters both S_02 (S_12) and S_22. With d = (1, 1, -1):
        //   d(S_02 / S_22) / dM_w[k] = d_k (M_u[k] / S_22 - 2 S_02 M_w[k] / S_22^2),
        // which needs the full S_02 (same for y with M_v, S_12).
        const T dpx_dS22 = -f * f * (ray_transforms[0] * ray_transforms[6] + ray_transforms[1] * ray_transforms[7] -
                                     ray_transforms[2] * ray_transforms[8]);  // -S_02 / S_22^2
        const T dpy_dS22 = -f * f * (ray_transforms[3] * ray_transforms[6] + ray_transforms[4] * ray_transforms[7] -
                                     ray_transforms[5] * ray_transforms[8]);  // -S_12 / S_22^2
        const T dpx_dT30 = ray_transforms[0] * f + 2 * dpx_dS22 * ray_transforms[6];
        const T dpx_dT31 = ray_transforms[1] * f + 2 * dpx_dS22 * ray_transforms[7];
        const T dpx_dT32 = -ray_transforms[2] * f - 2 * dpx_dS22 * ray_transforms[8];
        const T dpy_dT30 = ray_transforms[3] * f + 2 * dpy_dS22 * ray_transforms[6];
        const T dpy_dT31 = ray_transforms[4] * f + 2 * dpy_dS22 * ray_transforms[7];
        const T dpy_dT32 = -ray_transforms[5] * f - 2 * dpy_dS22 * ray_transforms[8];

        v_ray_transforms[0][0] += v_mean2d_x * dpx_dT00;
        v_ray_transforms[0][1] += v_mean2d_x * dpx_dT01;
        v_ray_transforms[0][2] += v_mean2d_x * dpx_dT02;
        v_ray_transforms[1][0] += v_mean2d_y * dpy_dT10;
        v_ray_transforms[1][1] += v_mean2d_y * dpy_dT11;
        v_ray_transforms[1][2] += v_mean2d_y * dpy_dT12;
        v_ray_transforms[2][0] += v_mean2d_x * dpx_dT30 + v_mean2d_y * dpy_dT30;
        v_ray_transforms[2][1] += v_mean2d_x * dpx_dT31 + v_mean2d_y * dpy_dT31;
        v_ray_transforms[2][2] += v_mean2d_x * dpx_dT32 + v_mean2d_y * dpy_dT32;
    }
}

// VJP of M = K [R s_u t_u | R s_v t_v | R p_k + t] and of the camera-space normal
// R t_w, given the total dL/dM (the rasterizer's term plus the splat-centre terms
// of surfel_center_vjp, summed by autograd).
template <typename T>
inline __device__ void ray_transforms_vjp(
    const vec3<T> v_normals,
    const mat3<T> R,    // world-to-camera rotation
    const mat3<T> K,    // camera intrinsics
    const vec3<T> mean_c,
    const vec4<T> quat,
    const vec2<T> scale,
    const mat3<T> &_v_ray_transforms,
    vec4<T> &v_quat,
    vec2<T> &v_scale,
    vec3<T> &v_mean
) {
    mat3<T> R_splat = quat_to_rotmat(quat);
    // _v_ray_transforms[i][j] is dL/d(ray transform)_ij: it was filled from a
    // row-major buffer, so as a GLM matrix it holds the transpose.
    mat3<T> v_ray_transform = glm::transpose(_v_ray_transforms);
    // ray transform = K * uv_to_cam, uv_to_cam = [R s_u t_u | R s_v t_v | R p_k + t]
    mat3<T> v_uv_to_cam = glm::transpose(K) * v_ray_transform;
    mat3<T> R_T = glm::transpose(R);
    // columns: gradients of s_u t_u, s_v t_v and p_k in world space
    mat3<T> v_RS = R_T * v_uv_to_cam;
    vec3<T> v_tn = R_T * v_normals;

    // Reuse the forward camera-facing sign for the normal gradient.
    vec3<T> tn = R * R_splat[2];
    T cos = glm::dot(-tn, mean_c);
    T multiplier = cos > 0 ? 1 : -1;
    v_tn *= multiplier;

    mat3<T> v_R_splat = mat3<T>(v_RS[0] * scale[0], v_RS[1] * scale[1], v_tn);

    quat_to_rotmat_vjp<T>(quat, v_R_splat, v_quat);
    v_scale[0] += (T)glm::dot(v_RS[0], R_splat[0]);
    v_scale[1] += (T)glm::dot(v_RS[1], R_splat[1]);

    v_mean += v_RS[2];
}

} // namespace gsplat

#endif // GSPLAT_CUDA_2DGS_CUH