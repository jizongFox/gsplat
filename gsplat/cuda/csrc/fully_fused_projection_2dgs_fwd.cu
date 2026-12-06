#include "bindings.h"
#include "helpers.cuh"
#include "transform.cuh"
#include "2dgs.cuh"

#include <glm/gtc/matrix_access.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>
#include <cuda.h>
#include <cuda_runtime.h>

namespace gsplat {

namespace cg = cooperative_groups;

/****************************************************************************
 * Projection of Gaussians (Single Batch) Forward Pass 2DGS
 ****************************************************************************/

template <typename T>
__global__ void fully_fused_projection_fwd_2dgs_kernel(
    const uint32_t C,
    const uint32_t N,
    const T *__restrict__ means,    // [N, 3]:  Gaussian means. (i.e. source points)
    const T *__restrict__ quats,    // [N, 4]:  Quaternions (No need to be normalized): This is the rotation component (for 2D)
    const T *__restrict__ scales,   // [N, 3]:  Scales. [N, 3] scales for x, y, z
    const T *__restrict__ viewmats, // [C, 4, 4] World-to-camera transformation
                                    // [R t]
                                    // [0 1]
    const T *__restrict__ Ks,       // [C, 3, 3]:  Projective transformation matrix
                                    // [f_x 0  c_x]
                                    // [0  f_y c_y]
                                    // [0   0   1]  : f_x, f_y are focal lengths, c_x, c_y is coords for camera center on screen space
    const int32_t image_width,       // Image width  pixels
    const int32_t image_height,      // Image height pixels
    const T near_plane,              // Near clipping plane (for finite range used in z sorting)
    const T far_plane,               // Far clipping plane (for finite range used in z sorting)
    const T radius_clip,             // Radius clipping threshold (through away small primitives)
    // outputs
    int32_t *__restrict__ radii, // [C, N]   The maximum radius of the projected Gaussians in pixel unit. Int32 tensor of shape [C, N].
    T *__restrict__ ray_transforms,      // [C, N, 3, 3] Row-major ray transform (equation (9) in paper, 3x3 form):
                                         //   [K R s_u t_u | K R s_v t_v | K (R p_k + t)]
                                         //   maps splat (u, v, 1) to pixel (x * z, y * z, z); rows are M_u, M_v, M_w
    T *__restrict__ normals      // [C, N, 3] The normals in camera spaces.
) {

    /**
     * ===============================================
     * Initialize execution and threading variables:
     * idx: global thread index
     * cid: camera id (N is the total number of primitives, C is the number of cameras)
     * gid: gaussian id (N is the total number of primitives, C is the number of cameras)

     * THIS KERNEL LAUNCHES PER PRIMITIVE PER CAMERA i.e. C*N THREADS IN TOTAL
     * ===============================================
    */

    // parallelize over C * N.
    uint32_t idx = cg::this_grid().thread_rank();  // get the thread index from grid
    if (idx >= C * N) {
        return;
    }
    const uint32_t cid = idx / N; // camera id
    const uint32_t gid = idx % N; // gaussian id

    /**
     * ===============================================
     * Load data and put together camera rotation / translation
     * ===============================================
    */

    // shift pointers to the current camera and gaussian
    means += gid * 3;      // find the mean of the primitive this thread is responsible for
    viewmats += cid * 16;  // step 4x4 camera matrix
    Ks += cid * 9;         // step 3x3 intrinsic matrix

    // glm is column-major but input is row-major
    // rotation component of the camera. Explicit Transpose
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
    // translation component of the camera
    vec3<T> t = vec3<T>(viewmats[3], viewmats[7], viewmats[11]);

    /**
     * ===============================================
     * Build the ray transform from splat (u, v) to pixel
     *
     * R, t: world-to-camera rotation / translation
     * t_u, t_v: unit tangent vectors of the splat in world space; s_u, s_v: scales
     * p_k: splat center in world space
     *
     * RS_camera = [R s_u t_u | R s_v t_v | R t_w] holds the scaled splat axes in
     * camera coordinates. Its third column is the normal direction, not used for (u, v).
     *
     * mean_c = R p_k + t is the splat center in camera space, so a splat point is
     * q_cam = u * R s_u t_u + v * R s_v t_v + mean_c
     *       = uv_to_cam * (u, v, 1)^T,   uv_to_cam = [R s_u t_u | R s_v t_v | R p_k + t]
     *
     * Applying K gives the ray transform:
     * (x * z, y * z, z)^T = K * uv_to_cam * (u, v, 1)^T
     * ray transform = K * uv_to_cam = [K R s_u t_u | K R s_v t_v | K (R p_k + t)]
     * ===============================================
    */

    // transform Gaussian center to camera space
    vec3<T> mean_c;
    pos_world_to_cam(R, t, glm::make_vec3(means), mean_c);

    // return this thread for overly small primitives
    if (mean_c.z < near_plane || mean_c.z > far_plane) {
        radii[idx] = 0;
        return;
    }

    quats += gid * 4;
    scales += gid * 3;

    mat3<T> RS_camera =
        R * quat_to_rotmat<T>(glm::make_vec4(quats)) *
        mat3<T>(scales[0], 0.0      , 0.0,
                0.0      , scales[1], 0.0,
                0.0      , 0.0      , 1.0);

    // [R s_u t_u | R s_v t_v | R p_k + t]: maps (u, v, 1) to camera space
    mat3<T> uv_to_cam = mat3<T>(RS_camera[0], RS_camera[1], mean_c);

    // projective transformation matrix: Camera -> Screen
    // Written row by row as on paper; GLM's constructor takes columns, so transpose.
    mat3<T> K = glm::transpose(
        mat3<T>(Ks[0], 0.0  , Ks[2],
                0.0  , Ks[4], Ks[5],
                0.0  , 0.0  , 1.0));

    // ray transform = [K R s_u t_u | K R s_v t_v | K (R p_k + t)]  (3x3)
    // maps splat q = (u, v, 1)^T to pixel (x * z, y * z, z)^T, with camera-space depth z.
    mat3<T> ray_transform = K * uv_to_cam;
    /**
     * ===============================================
     * Compute AABB
     * ===============================================
     */

    // compute AABB
    const vec3<T> M_u = glm::row(ray_transform, 0);  // gives x * z
    const vec3<T> M_v = glm::row(ray_transform, 1);  // gives y * z
    const vec3<T> M_w = glm::row(ray_transform, 2);  // gives z

    // The 1-sigma circle u^2 + v^2 = 1, i.e. (u, v, 1) diag(1, 1, -1) (u, v, 1)^T = 0.
    // Its dual conic (which lines a u + b v + c = 0 are tangent to the circle) is
    // diag(1, 1, -1)^{-1} = diag(1, 1, -1), acting on line coefficients (a, b, c).
    // On screen the dual conic becomes S = M diag(1, 1, -1) M^T (M: the ray transform):
    // a screen line l is tangent to the projected ellipse iff l^T S l = 0.
    // S_ij = sum(dual_conic_diag * M_i * M_j) with M_i in {M_u, M_v, M_w}
    // (vec3 * vec3 is component-wise in GLM).
    const vec3<T> dual_conic_diag = vec3<T>(1.0f, 1.0f, -1.0f);

    // ==============================================
    // Earlier point-sampling sketch for estimating the center and radius
    // ==============================================
    // const vec3<T> mean_ray = ray_transform * vec3<T>(0.0f, 0.0f, -1.0f);
    // const vec3<T> temp_point_ray = ray_transform * vec3<T>(1.0f, 1.0f, -1.0f);

    // const vec2<T> mean2d = vec2<T>(mean_ray.x / mean_ray.z, mean_ray.y / mean_ray.z);
    // const vec2<T> half_extend_p = vec2<T>(temp_point_ray.x / temp_point_ray.z, temp_point_ray.y / temp_point_ray.z) - mean2d;
    // const vec2<T> half_extend = vec2<T>(half_extend_p.x * half_extend_p.x, half_extend_p.y * half_extend_p.y);

    // ==============================================
    // pro implementation
    // ==============================================
    // this is purely resulted from algebraic manipulation
    // check here for details: https://github.com/hbb1/diff-surfel-rasterization/issues/8#issuecomment-2138069016
    //
    // S_22 = (R s_u t_u).z^2 + (R s_v t_v).z^2 - mean_c.z^2 (K's last row is (0, 0, 1)).
    // S_22 < 0 when the circle lies in front of the camera (an ellipse on screen);
    // S_22 = 0 when it touches the plane z = 0 and the projection is unbounded.
    const T S_22 = sum(dual_conic_diag * M_w * M_w);

    // ill-conditioned primitives will have S_22 = 0.0f, we ignore them
    if (S_22 == 0.0f) {
        radii[idx] = 0;
        return;
    }

    // Vertical tangent lines x = a, i.e. l = (1, 0, -a), solve l^T S l = 0:
    //   S_00 - 2 a S_02 + a^2 S_22 = 0, with roots a_1, a_2 (left / right tangents).
    // Same for horizontal tangents y = b with S_11, S_12.
    //
    // ellipse center = midpoint of the tangents: (a_1 + a_2) / 2 = S_02 / S_22 (Vieta).
    // This is the center of the projected 1-sigma ellipse, not the projection of the
    // splat center (K (R p_k + t) divided by its z); the two agree only when the
    // splat faces the camera. Only culling uses it here; surfel_centers_fwd_2dgs
    // outputs means2d (and depths = M_w.z = mean_c.z) from the stored ray transform.
    const vec2<T> mean2d = surfel_center(M_u, M_v, M_w);
    const vec3<T> f = (1 / S_22) * dual_conic_diag;

    // squared half width: ((a_1 - a_2) / 2)^2 = mean2d.x^2 - a_1 a_2
    //                                         = mean2d.x^2 - S_00 / S_22 (same for y with S_11)
    const vec2<T> S_00_11_over_S_22 = {sum(f * M_u * M_u), sum(f * M_v * M_v)};
    const vec2<T> half_extend = mean2d * mean2d - S_00_11_over_S_22;

    // ==============================================
    // half_extend is squared and in 1-sigma units; the radius covers 3 sigma
    const T radius =
        (3.f * sqrt(max(1e-4, max(half_extend.x, half_extend.y))));

    if (radius <= radius_clip) {
        radii[idx] = 0;
        return;
    }

    // CULLING STEP:
    // mask out gaussians outside the image region
    if (mean2d.x + radius <= 0 || mean2d.x - radius >= image_width ||
        mean2d.y + radius <= 0 || mean2d.y - radius >= image_height) {
        radii[idx] = 0;  
        return;
    }

    // normals dual visible
    vec3<T> normal = RS_camera[2];
    // flip normal if it is pointing away from the camera
    T multipler = glm::dot(-normal, mean_c) > 0 ? 1 : -1;
    normal *= multipler;

    // write to outputs
    radii[idx] = (int32_t)ceil(radius);

    // row major storing of the ray transform
    ray_transforms[idx * 9] = M_u.x;
    ray_transforms[idx * 9 + 1] = M_u.y;
    ray_transforms[idx * 9 + 2] = M_u.z;
    ray_transforms[idx * 9 + 3] = M_v.x;
    ray_transforms[idx * 9 + 4] = M_v.y;
    ray_transforms[idx * 9 + 5] = M_v.z;
    ray_transforms[idx * 9 + 6] = M_w.x;
    ray_transforms[idx * 9 + 7] = M_w.y;
    ray_transforms[idx * 9 + 8] = M_w.z;

    // primitive normals
    normals[idx * 3] = normal.x;
    normals[idx * 3 + 1] = normal.y;
    normals[idx * 3 + 2] = normal.z;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fully_fused_projection_fwd_2dgs_tensor(
    const torch::Tensor &means,    // [N, 3]
    const torch::Tensor &quats,    // [N, 4]
    const torch::Tensor &scales,   // [N, 3]
    const torch::Tensor &viewmats, // [C, 4, 4]
    const torch::Tensor &Ks,       // [C, 3, 3]
    const uint32_t image_width,
    const uint32_t image_height,
    const float eps2d,
    const float near_plane,
    const float far_plane,
    const float radius_clip
) {
    GSPLAT_DEVICE_GUARD(means);
    GSPLAT_CHECK_INPUT(means);
    GSPLAT_CHECK_INPUT(quats);
    GSPLAT_CHECK_INPUT(scales);
    GSPLAT_CHECK_INPUT(viewmats);
    GSPLAT_CHECK_INPUT(Ks);

    uint32_t N = means.size(0);    // number of gaussians
    uint32_t C = viewmats.size(0); // number of cameras
    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor radii =
        torch::empty({C, N}, means.options().dtype(torch::kInt32));
    torch::Tensor ray_transforms = torch::empty({C, N, 3, 3}, means.options());
    torch::Tensor normals = torch::empty({C, N, 3}, means.options());

    if (C && N) {
        fully_fused_projection_fwd_2dgs_kernel<float>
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
                near_plane,
                far_plane,
                radius_clip,
                radii.data_ptr<int32_t>(),
                ray_transforms.data_ptr<float>(),
                normals.data_ptr<float>()
            );
    }
    return std::make_tuple(radii, ray_transforms, normals);
}

/****************************************************************************
 * Splat-centre outputs of the 2DGS projection, forward
 ****************************************************************************/

// means2d and depths from the ray transform M: the centre of the projected
// footprint (surfel_center) and the camera z of the splat centre, M_w.z (K's
// last row is (0, 0, 1)). Rows are [C * N] (unpacked) or [nnz] (packed); culled
// rows (radii <= 0, M never written) get 0.
template <typename T>
__global__ void surfel_centers_fwd_2dgs_kernel(
    const uint32_t n_rows,
    const int32_t *__restrict__ radii,    // [n_rows]
    const T *__restrict__ ray_transforms, // [n_rows, 3, 3]
    T *__restrict__ means2d,              // [n_rows, 2]
    T *__restrict__ depths                // [n_rows]
) {
    const uint32_t idx = cg::this_grid().thread_rank();
    if (idx >= n_rows) {
        return;
    }
    if (radii[idx] <= 0) {
        means2d[idx * 2] = 0;
        means2d[idx * 2 + 1] = 0;
        depths[idx] = 0;
        return;
    }
    ray_transforms += idx * 9;
    const vec3<T> M_u = glm::make_vec3(ray_transforms);
    const vec3<T> M_v = glm::make_vec3(ray_transforms + 3);
    const vec3<T> M_w = glm::make_vec3(ray_transforms + 6);
    const vec2<T> mean2d = surfel_center(M_u, M_v, M_w);
    means2d[idx * 2] = mean2d.x;
    means2d[idx * 2 + 1] = mean2d.y;
    depths[idx] = M_w.z;
}

std::tuple<torch::Tensor, torch::Tensor> surfel_centers_fwd_2dgs_tensor(
    const torch::Tensor &radii,         // [C, N] or [nnz]
    const torch::Tensor &ray_transforms // [C, N, 3, 3] or [nnz, 3, 3]
) {
    GSPLAT_DEVICE_GUARD(ray_transforms);
    GSPLAT_CHECK_INPUT(radii);
    GSPLAT_CHECK_INPUT(ray_transforms);
    TORCH_CHECK(
        ray_transforms.dim() == radii.dim() + 2 &&
            ray_transforms.sizes().slice(0, radii.dim()) == radii.sizes() &&
            ray_transforms.size(-2) == 3 && ray_transforms.size(-1) == 3,
        "ray_transforms must hold a 3x3 matrix per entry of radii"
    );
    const uint32_t n_rows = radii.numel();
    std::vector<int64_t> means2d_shape = radii.sizes().vec();
    means2d_shape.push_back(2);
    torch::Tensor means2d = torch::empty(means2d_shape, ray_transforms.options());
    torch::Tensor depths = torch::empty(radii.sizes(), ray_transforms.options());
    if (n_rows) {
        at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
        surfel_centers_fwd_2dgs_kernel<float>
            <<<(n_rows + GSPLAT_N_THREADS - 1) / GSPLAT_N_THREADS,
               GSPLAT_N_THREADS,
               0,
               stream>>>(
                n_rows,
                radii.data_ptr<int32_t>(),
                ray_transforms.data_ptr<float>(),
                means2d.data_ptr<float>(),
                depths.data_ptr<float>()
            );
    }
    return std::make_tuple(means2d, depths);
}

} // namespace gsplat