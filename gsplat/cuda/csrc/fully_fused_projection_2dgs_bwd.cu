#include "bindings.h"
#include "helpers.cuh"
#include "transform.cuh"
#include "2dgs.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>
#include <cuda.h>
#include <cuda_runtime.h>

namespace gsplat {

namespace cg = cooperative_groups;

/****************************************************************************
 * Projection of Gaussians (Batched) Backward Pass
 ****************************************************************************/
template <typename T>
__global__ void fully_fused_projection_bwd_2dgs_kernel(
    // fwd inputs
    const uint32_t C,
    const uint32_t N,
    const T *__restrict__ means,    // [N, 3]
    const T *__restrict__ quats,    // [N, 4]
    const T *__restrict__ scales,   // [N, 3]
    const T *__restrict__ viewmats, // [C, 4, 4]
    const T *__restrict__ Ks,       // [C, 3, 3]
    const int32_t image_width,
    const int32_t image_height,
    // fwd outputs
    const int32_t *__restrict__ radii, // [C, N]
    // grad outputs
    const T *__restrict__ v_normals,        // [C, N, 3]
    const T *__restrict__ v_ray_transforms, // [C, N, 3, 3], total dL/dM
    // grad inputs
    T *__restrict__ v_means,   // [N, 3]
    T *__restrict__ v_quats,   // [N, 4]
    T *__restrict__ v_scales,  // [N, 3]
    T *__restrict__ v_viewmats, // [C, 4, 4] optional
    T *__restrict__ v_Ks        // [C, 3, 3] optional, fx, fy, cx, cy entries
) {
    // parallelize over C * N.
    uint32_t idx = cg::this_grid().thread_rank();
    if (idx >= C * N || radii[idx] <= 0) {
        return;
    }
    const uint32_t cid = idx / N; // camera id
    const uint32_t gid = idx % N; // gaussian id

    // shift pointers to the current camera and gaussian
    means += gid * 3;
    viewmats += cid * 16;
    Ks += cid * 9;

    v_normals += idx * 3;
    v_ray_transforms += idx * 9;

    // transform Gaussian to camera space
    mat3<T> R = mat3<T>(
        viewmats[0],
        viewmats[4],
        viewmats[8], // 1st column
        viewmats[1],
        viewmats[5],
        viewmats[9], // 2nd column
        viewmats[2],
        viewmats[6],
        viewmats[10] // 3rd column
    );
    vec3<T> t = vec3<T>(viewmats[3], viewmats[7], viewmats[11]);
    vec3<T> mean_c;
    pos_world_to_cam(R, t, glm::make_vec3(means), mean_c);

    vec4<T> quat = glm::make_vec4(quats + gid * 4);
    vec2<T> scale = glm::make_vec2(scales + gid * 3);

    // K written row by row; GLM's constructor takes columns, so transpose
    mat3<T> K = glm::transpose(
        mat3<T>(Ks[0], 0.0  , Ks[2],
                0.0  , Ks[4], Ks[5],
                0.0  , 0.0  , 1.0));

    mat3<T> _v_ray_transforms = mat3<T>(
        v_ray_transforms[0],
        v_ray_transforms[1],
        v_ray_transforms[2],
        v_ray_transforms[3],
        v_ray_transforms[4],
        v_ray_transforms[5],
        v_ray_transforms[6],
        v_ray_transforms[7],
        v_ray_transforms[8]
    );

    vec3<T> v_normal = glm::make_vec3(v_normals);

    vec3<T> v_mean(0.f);
    vec2<T> v_scale(0.f);
    vec4<T> v_quat(0.f);
    ray_transforms_vjp(
        v_normal, R, K, mean_c, quat, scale, _v_ray_transforms, v_quat, v_scale, v_mean
    );

    // #if __CUDA_ARCH__ >= 700
    // write out results with warp-level reduction
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    auto warp_group_g = cg::labeled_partition(warp, gid);
    if (v_means != nullptr) {
        warpSum(v_mean, warp_group_g);
        if (warp_group_g.thread_rank() == 0) {
            v_means += gid * 3;
            GSPLAT_PRAGMA_UNROLL
            for (uint32_t i = 0; i < 3; i++) {
                gpuAtomicAdd(v_means + i, v_mean[i]);
            }
        }
    }

    // Directly output gradients w.r.t. the quaternion and scale
    warpSum(v_quat, warp_group_g);
    warpSum(v_scale, warp_group_g);
    if (warp_group_g.thread_rank() == 0) {
        v_quats += gid * 4;
        v_scales += gid * 3;
        gpuAtomicAdd(v_quats, v_quat[0]);
        gpuAtomicAdd(v_quats + 1, v_quat[1]);
        gpuAtomicAdd(v_quats + 2, v_quat[2]);
        gpuAtomicAdd(v_quats + 3, v_quat[3]);
        gpuAtomicAdd(v_scales, v_scale[0]);
        gpuAtomicAdd(v_scales + 1, v_scale[1]);
    }

    if (v_viewmats == nullptr && v_Ks == nullptr) {
        return;
    }
    // Camera gradients through M = K U, U = uv_to_cam = [R s_u t_u | R s_v t_v | R p + t]
    // = [R | t] B with B = [s_u t_u, s_v t_v, p; 0, 0, 1] (world splat axes and centre).
    // _v_ray_transforms[i][j] holds the total dL/dM_ij (row i, column j).
    mat3<T> local_R = quat_to_rotmat<T>(quat);
    const vec3<T> b0 = local_R[0] * scale[0];
    const vec3<T> b1 = local_R[1] * scale[1];
    const vec3<T> p = glm::make_vec3(means);
    auto warp_group_c = cg::labeled_partition(warp, cid);

    if (v_viewmats != nullptr) {
        // dL/d[R | t] = K^T dL/dM B^T, plus the normal term through R.
        T H[3][4];
        GSPLAT_PRAGMA_UNROLL
        for (uint32_t i = 0; i < 3; ++i) {
            const vec3<T> vM_i = vec3<T>(
                _v_ray_transforms[i][0], _v_ray_transforms[i][1], _v_ray_transforms[i][2]
            );
            const vec3<T> h = vM_i[0] * b0 + vM_i[1] * b1 + vM_i[2] * p;
            H[i][0] = h[0];
            H[i][1] = h[1];
            H[i][2] = h[2];
            H[i][3] = vM_i[2];
        }
        const vec3<T> local_normal = local_R[2];
        const T multiplier = glm::dot(-(R * local_normal), mean_c) > 0 ? 1 : -1;
        T v_view[12];
        GSPLAT_PRAGMA_UNROLL
        for (uint32_t e = 0; e < 4; ++e) {
            v_view[e] = K[0][0] * H[0][e];
            v_view[4 + e] = K[1][1] * H[1][e];
            v_view[8 + e] = K[2][0] * H[0][e] + K[2][1] * H[1][e] + H[2][e];
        }
        GSPLAT_PRAGMA_UNROLL
        for (uint32_t i = 0; i < 3; ++i) {
            GSPLAT_PRAGMA_UNROLL
            for (uint32_t j = 0; j < 3; ++j) {
                v_view[4 * i + j] += multiplier * v_normal[i] * local_normal[j];
            }
        }
        warpSum<12, T>(v_view, warp_group_c);
        if (warp_group_c.thread_rank() == 0) {
            v_viewmats += cid * 16;
            GSPLAT_PRAGMA_UNROLL
            for (uint32_t k = 0; k < 12; ++k) {
                gpuAtomicAdd(v_viewmats + k, v_view[k]);
            }
        }
    }

    if (v_Ks != nullptr) {
        // dL/dK = dL/dM U^T; only fx, fy, cx and cy are parameters.
        const vec3<T> u0 = R * b0;
        const vec3<T> u1 = R * b1;
        T v_K[4];
        GSPLAT_PRAGMA_UNROLL
        for (uint32_t i = 0; i < 2; ++i) {
            const vec3<T> vM_i = vec3<T>(
                _v_ray_transforms[i][0], _v_ray_transforms[i][1], _v_ray_transforms[i][2]
            );
            // G_ik = sum_j dL/dM_ij U_kj; G_00 (fx), G_11 (fy), G_02 (cx), G_12 (cy)
            v_K[i] = vM_i[0] * u0[i] + vM_i[1] * u1[i] + vM_i[2] * mean_c[i];
            v_K[2 + i] = vM_i[0] * u0[2] + vM_i[1] * u1[2] + vM_i[2] * mean_c[2];
        }
        warpSum<4, T>(v_K, warp_group_c);
        if (warp_group_c.thread_rank() == 0) {
            v_Ks += cid * 9;
            gpuAtomicAdd(v_Ks, v_K[0]);
            gpuAtomicAdd(v_Ks + 4, v_K[1]);
            gpuAtomicAdd(v_Ks + 2, v_K[2]);
            gpuAtomicAdd(v_Ks + 5, v_K[3]);
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fully_fused_projection_bwd_2dgs_tensor(
    // fwd inputs
    const torch::Tensor &means,    // [N, 3]
    const torch::Tensor &quats,    // [N, 4]
    const torch::Tensor &scales,   // [N, 3]
    const torch::Tensor &viewmats, // [C, 4, 4]
    const torch::Tensor &Ks,       // [C, 3, 3]
    const uint32_t image_width,
    const uint32_t image_height,
    // fwd outputs
    const torch::Tensor &radii, // [C, N]
    // grad outputs
    const torch::Tensor &v_normals,        // [C, N, 3]
    const torch::Tensor &v_ray_transforms, // [C, N, 3, 3], total dL/dM
    const bool viewmats_requires_grad,
    const bool Ks_requires_grad
) {
    GSPLAT_DEVICE_GUARD(means);
    GSPLAT_CHECK_INPUT(means);
    GSPLAT_CHECK_INPUT(quats);
    GSPLAT_CHECK_INPUT(scales);
    GSPLAT_CHECK_INPUT(viewmats);
    GSPLAT_CHECK_INPUT(Ks);
    GSPLAT_CHECK_INPUT(radii);
    GSPLAT_CHECK_INPUT(v_normals);
    GSPLAT_CHECK_INPUT(v_ray_transforms);

    uint32_t N = means.size(0);    // number of gaussians
    uint32_t C = viewmats.size(0); // number of cameras
    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor v_means = torch::zeros_like(means);
    torch::Tensor v_quats = torch::zeros_like(quats);
    torch::Tensor v_scales = torch::zeros_like(scales);
    torch::Tensor v_viewmats, v_Ks;
    if (viewmats_requires_grad) {
        v_viewmats = torch::zeros_like(viewmats);
    }
    if (Ks_requires_grad) {
        v_Ks = torch::zeros_like(Ks);
    }
    if (C && N) {
        fully_fused_projection_bwd_2dgs_kernel<float>
            <<<(C * N + GSPLAT_N_THREADS - 1) / GSPLAT_N_THREADS,
               GSPLAT_N_THREADS,
               0,
               stream>>>(
                C,
                N,
                means.data_ptr<float>(),
                quats.data_ptr<float>(),
                scales.data_ptr<float>(),
                viewmats.data_ptr<float>(),
                Ks.data_ptr<float>(),
                image_width,
                image_height,
                radii.data_ptr<int32_t>(),
                v_normals.data_ptr<float>(),
                v_ray_transforms.data_ptr<float>(),
                v_means.data_ptr<float>(),
                v_quats.data_ptr<float>(),
                v_scales.data_ptr<float>(),
                viewmats_requires_grad ? v_viewmats.data_ptr<float>() : nullptr,
                Ks_requires_grad ? v_Ks.data_ptr<float>() : nullptr
            );
    }
    return std::make_tuple(v_means, v_quats, v_scales, v_viewmats, v_Ks);
}

/****************************************************************************
 * Splat-centre outputs of the 2DGS projection, backward
 ****************************************************************************/

// dL/dM of means2d and depths, which the projection derives from the ray
// transform M; see surfel_center_vjp. Rows are [C * N] (unpacked) or [nnz]
// (packed); culled rows (radii <= 0, M never written) get 0.
template <typename T>
__global__ void surfel_centers_bwd_2dgs_kernel(
    const uint32_t n_rows,
    const int32_t *__restrict__ radii,     // [n_rows]
    const T *__restrict__ ray_transforms,  // [n_rows, 3, 3]
    const T *__restrict__ v_means2d,       // [n_rows, 2] optional
    const T *__restrict__ v_depths,        // [n_rows] optional
    T *__restrict__ v_ray_transforms       // [n_rows, 3, 3], zero-initialized
) {
    const uint32_t idx = cg::this_grid().thread_rank();
    if (idx >= n_rows || radii[idx] <= 0) {
        return;
    }
    mat3<T> v_M(0.f);
    surfel_center_vjp<T>(
        ray_transforms + idx * 9,
        v_means2d != nullptr ? v_means2d[idx * 2] : T(0),
        v_means2d != nullptr ? v_means2d[idx * 2 + 1] : T(0),
        v_depths != nullptr ? v_depths[idx] : T(0),
        v_M
    );
    v_ray_transforms += idx * 9;
    GSPLAT_PRAGMA_UNROLL
    for (uint32_t i = 0; i < 3; ++i) {
        GSPLAT_PRAGMA_UNROLL
        for (uint32_t j = 0; j < 3; ++j) {
            v_ray_transforms[i * 3 + j] = v_M[i][j];
        }
    }
}

torch::Tensor surfel_centers_bwd_2dgs_tensor(
    const torch::Tensor &radii,                    // [C, N] or [nnz]
    const torch::Tensor &ray_transforms,           // [C, N, 3, 3] or [nnz, 3, 3]
    const at::optional<torch::Tensor> &v_means2d,  // [C, N, 2] or [nnz, 2]
    const at::optional<torch::Tensor> &v_depths    // [C, N] or [nnz]
) {
    GSPLAT_DEVICE_GUARD(ray_transforms);
    GSPLAT_CHECK_INPUT(radii);
    GSPLAT_CHECK_INPUT(ray_transforms);
    if (v_means2d.has_value()) {
        GSPLAT_CHECK_INPUT(v_means2d.value());
    }
    if (v_depths.has_value()) {
        GSPLAT_CHECK_INPUT(v_depths.value());
    }
    const uint32_t n_rows = radii.numel();
    TORCH_CHECK(ray_transforms.numel() == 9 * (int64_t)n_rows, "ray_transforms must hold 3x3 per row of radii");
    torch::Tensor v_ray_transforms = torch::zeros_like(ray_transforms);
    if (n_rows) {
        at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
        surfel_centers_bwd_2dgs_kernel<float>
            <<<(n_rows + GSPLAT_N_THREADS - 1) / GSPLAT_N_THREADS,
               GSPLAT_N_THREADS,
               0,
               stream>>>(
                n_rows,
                radii.data_ptr<int32_t>(),
                ray_transforms.data_ptr<float>(),
                v_means2d.has_value() ? v_means2d.value().data_ptr<float>() : nullptr,
                v_depths.has_value() ? v_depths.value().data_ptr<float>() : nullptr,
                v_ray_transforms.data_ptr<float>()
            );
    }
    return v_ray_transforms;
}

} // namespace gsplat
