#include "bindings.h"
#include "helpers.cuh"
#include "types.cuh"
#include "2dgs.cuh"
#include "raster_alpha_2dgs.cuh"
#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

namespace gsplat {

namespace cg = cooperative_groups;

/****************************************************************************
 * Rasterization to Pixels Backward Pass 2DGS
 ****************************************************************************/
template <uint32_t COLOR_DIM, typename S, bool INTERSECTION>
__global__ void rasterize_to_pixels_bwd_2dgs_kernel(
    const uint32_t C,    // number of cameras
    const uint32_t N,    // number of gaussians
    const uint32_t n_isects,  // number of ray-primitive intersections.
    const bool packed,       // whether the input tensors are packed
    // fwd inputs
    const vec2<S> *__restrict__ means2d,   // Projected Gaussian means. [C, N, 2] if packed is False, [nnz, 2] if packed is True.
    const S *__restrict__ ray_transforms,  // row-major ray transforms [K R s_u t_u | K R s_v t_v | K (R p_k + t)]. [C, N, 3, 3] if packed is False, [nnz, 3, 3] if packed is True.
                                           // Each maps splat (u, v, 1) to pixel (x * z, y * z, z); rows are M_u, M_v, M_w.
    const S *__restrict__ colors,      // [C, N, COLOR_DIM] or [nnz, COLOR_DIM]  // Gaussian colors or ND features.
    const S *__restrict__ normals,     // [C, N, 3] or [nnz, 3]                  // The normals in camera space.
    const S *__restrict__ opacities,   // [C, N] or [nnz]                        // Gaussian opacities that support per-view values.
    const S *__restrict__ backgrounds, // [C, COLOR_DIM]                         // Background colors on camera basis
    const bool *__restrict__ masks,    // [C, tile_height, tile_width]           // Optional tile mask to skip rendering GS to masked tiles.

    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const int32_t *__restrict__ tile_offsets, // [C, tile_height, tile_width]
    const int32_t *__restrict__ flatten_ids,  // [n_isects]
    const bool replace_depth_channel,         // INTERSECTION: the forward composited the hit depth in the last channel (raster_alpha_2dgs.cuh)

    // fwd outputs
    const S *__restrict__ render_colors,    // [C, image_height, image_width,
                                            // COLOR_DIM]
    const S *__restrict__ render_alphas,    // [C, image_height, image_width, 1]
    const int32_t *__restrict__ last_ids,   // [C, image_height, image_width]     // the id to last gaussian that got intersected 
    const int32_t *__restrict__ median_ids, // [C, image_height, image_width]     // the id to the gaussian that brings the opacity over 0.5
    const S *__restrict__ center_depth_moment, // [C, image_height, image_width, 1] in the intersection mode, else nullptr // sum(T_i alpha_i z_center_i) from the forward

    // grad outputs
    const S *__restrict__ v_render_colors,  // [C, image_height, image_width,     // RGB
                                            // COLOR_DIM]
    const S *__restrict__ v_render_alphas,  // [C, image_height, image_width, 1]  // total opacities.
    const S *__restrict__ v_render_normals, // [C, image_height, image_width, 3]  // camera space normals
    const S *__restrict__ v_render_distort, // [C, image_height, image_width, 1]  // mip-nerf 360 distorts
    const S *__restrict__ v_render_median,  // [C, image_height, image_width, 1]  // the median depth

    // grad inputs
    vec2<S> *__restrict__ v_means2d_abs, // [C, N, 2] or [nnz, 2]
    vec2<S> *__restrict__ v_means2d,     // [C, N, 2] or [nnz, 2]
    S *__restrict__ v_ray_transforms,            // [C, N, 3, 3] or [nnz, 3, 3]
    S *__restrict__ v_colors,    // [C, N, COLOR_DIM] or [nnz, COLOR_DIM]
    S *__restrict__ v_opacities, // [C, N] or [nnz]
    S *__restrict__ v_normals    // [C, N, 3] or [nnz, 3]
) {
    /**
     * ==============================
     * Set up the thread blocks
     * blocks are assigned tilewise, and threads are assigned pixelwise
     * ==============================
     */
    auto block = cg::this_thread_block();
    uint32_t camera_id = block.group_index().x;
    uint32_t tile_id = block.group_index().y * tile_width + block.group_index().z;
    uint32_t i = block.group_index().y * tile_size + block.thread_index().y;
    uint32_t j = block.group_index().z * tile_size + block.thread_index().x;

    tile_offsets += camera_id * tile_height * tile_width;
    render_alphas += camera_id * image_height * image_width;
    render_colors += camera_id * image_height * image_width * COLOR_DIM;
    
    last_ids += camera_id * image_height * image_width;
    median_ids += camera_id * image_height * image_width;

    v_render_colors += camera_id * image_height * image_width * COLOR_DIM;
    v_render_alphas += camera_id * image_height * image_width;
    v_render_normals += camera_id * image_height * image_width * 3;
    v_render_median += camera_id * image_height * image_width;


    if (backgrounds != nullptr) {
        backgrounds += camera_id * COLOR_DIM;
    }
    if (masks != nullptr) {
        masks += camera_id * tile_height * tile_width;
    }
    if (v_render_distort != nullptr) {
        v_render_distort += camera_id * image_height * image_width;
    }
    if constexpr (INTERSECTION) {
        center_depth_moment += camera_id * image_height * image_width;
    }

    // when the mask is provided, do nothing and return if
    // this tile is labeled as False
    if (masks != nullptr && !masks[tile_id]) {
        return;
    }

    const S px = (S)j + 0.5f;
    const S py = (S)i + 0.5f;
    // clamp this value to the last pixel
    const int32_t pix_id =
        min(i * image_width + j, image_width * image_height - 1);

    // keep not rasterizing threads around for reading data
    bool inside = (i < image_height && j < image_width);

    // have all threads in tile process the same gaussians in batches
    // first collect gaussians between range.x and range.y in batches
    // which gaussians to look through in this tile
    int32_t range_start = tile_offsets[tile_id];
    int32_t range_end =
        (camera_id == C - 1) && (tile_id == tile_width * tile_height - 1)
            ? n_isects
            : tile_offsets[tile_id + 1];
    const uint32_t block_size = block.size();
    // number of batches needed to process all gaussians in this tile
    const uint32_t num_batches = (range_end - range_start + block_size - 1) / block_size;

    /**
    * ==============================
    * Memory Allocation
    * Memory is laid out as:
    * | pix_x : pix_y : opac | M_u : M_v : M_w | rgb : normal |
    * ==============================
    */

    extern __shared__ int s[];
    int32_t *id_batch = (int32_t *)s; // [block_size]

    vec3<S> *xy_opacity_batch = reinterpret_cast<vec3<float> *>(&id_batch[block_size]); // [block_size]
    vec3<S> *M_u_batch = reinterpret_cast<vec3<float> *>(&xy_opacity_batch[block_size]); // [block_size]
    vec3<S> *M_v_batch = reinterpret_cast<vec3<float> *>(&M_u_batch[block_size]); // [block_size]
    vec3<S> *M_w_batch = reinterpret_cast<vec3<float> *>(&M_v_batch[block_size]); // [block_size]

    // extended memory block
    S *rgbs_batch = (S *)&M_w_batch[block_size]; // [block_size * COLOR_DIM]
    S *normals_batch = &rgbs_batch[block_size * COLOR_DIM]; // [block_size * 3]

    // this is the T AFTER the last gaussian in this pixel
    S T_final = 1.0f - render_alphas[pix_id];
    S T = T_final;

    // Blended features of the farther surfels already visited in reverse.
    // Their contribution also changes with the current surfel's alpha.
    S buffer[COLOR_DIM] = {0.f};
    S buffer_normals[3] = {0.f};

    // Last contributing entry in flatten_ids, which bounds the replay.
    const int32_t bin_final = inside ? last_ids[pix_id] : 0;

    // The forward-selected entry in flatten_ids receives the median gradient.
    const int32_t median_idx = inside ? median_ids[pix_id] : 0;

    /**
    * ==============================
    * Fetching Data
    * ==============================
    */

    // df/d_out for this pixel (within register)
    // FETCH COLOR GRADIENT
    S v_render_c[COLOR_DIM];
    GSPLAT_PRAGMA_UNROLL
    for (uint32_t k = 0; k < COLOR_DIM; ++k) {
        v_render_c[k] = v_render_colors[pix_id * COLOR_DIM + k];
    }

    // FETCH ALPHA GRADIENT
    const S v_render_a = v_render_alphas[pix_id];
    S v_render_n[3];

    // Fetch the gradient of the blended camera-space normal.
    GSPLAT_PRAGMA_UNROLL
    for (uint32_t k = 0; k < 3; ++k) {
        v_render_n[k] = v_render_normals[pix_id * 3 + k];
    }

    // PREPARE FOR DISTORTION (IF DISTORSION LOSS ENABLED)
    S v_distort = 0.f;
    S accum_d, accum_w;
    S accum_d_buffer, accum_w_buffer, distort_buffer;
    if (v_render_distort != nullptr) {
        v_distort = v_render_distort[pix_id];
        // total centre-depth moment sum(T_i alpha_i z_center_i): in the
        // intersection mode the depth channel may hold hit depths, so the
        // forward kept it; otherwise the depth channel without its background
        if constexpr (INTERSECTION) {
            accum_d_buffer = center_depth_moment[pix_id];
        } else {
            accum_d_buffer =
                render_colors[pix_id * COLOR_DIM + COLOR_DIM - 1];
            if (backgrounds != nullptr) {
                accum_d_buffer -= T_final * backgrounds[COLOR_DIM - 1];
            }
        }
        accum_d = accum_d_buffer;
        accum_w_buffer = render_alphas[pix_id];
        accum_w = accum_w_buffer;
        distort_buffer = 0.f;
    }

    // median depth gradients
    S v_median = v_render_median[pix_id];

    // collect and process batches of gaussians
    // each thread loads one gaussian at a time before rasterizing
    const uint32_t tr = block.thread_rank();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);

    // find the maximum final gaussian ids in the thread warp.
    // this gives the last gaussian id that have intersected with any pixels in the warp
    const int32_t warp_bin_final = cg::reduce(warp, bin_final, cg::greater<int>());

    /**
     * =======================================================
     * Calculating Derivatives
     * =======================================================
     */
     // loop over all batches of primitives 
    for (uint32_t b = 0; b < num_batches; ++b) {
        // resync all threads before writing next batch of shared mem
        block.sync();

        // each thread fetch 1 gaussian from back to front
        // 0 index will be furthest back in batch
        // index of gaussian to load
        // batch end is the index of the last gaussian in the batch
        // These values can be negative so must be int32 instead of uint32

        // loop factors:
        // we start with loop end and interate backwards
        const int32_t batch_end = range_end - 1 - block_size * b;
        const int32_t batch_size = min(block_size, batch_end + 1 - range_start);

        // VERY IMPORTANT HERE!
        // we are looping from back to front
        // so we are processing the gaussians in the order of closest to furthest
        // if you use symbolic solver on splatting rendering equations you will see
        const int32_t idx = batch_end - tr;

        /*
        * Fetch Gaussian Primitives and STORE THEM IN REVERSE ORDER
        */
        if (idx >= range_start) {
            int32_t g = flatten_ids[idx]; // flatten index in [C * N] or [nnz]
            id_batch[tr] = g;
            const vec2<S> xy = means2d[g];
            const S opac = opacities[g];
            xy_opacity_batch[tr] = {xy.x, xy.y, opac};

            M_u_batch[tr] = {
                ray_transforms[g * 9], ray_transforms[g * 9 + 1], ray_transforms[g * 9 + 2]
            };
            M_v_batch[tr] = {
                ray_transforms[g * 9 + 3], ray_transforms[g * 9 + 4], ray_transforms[g * 9 + 5]
            };
            M_w_batch[tr] = {
                ray_transforms[g * 9 + 6], ray_transforms[g * 9 + 7], ray_transforms[g * 9 + 8]
            };
            GSPLAT_PRAGMA_UNROLL
            for (uint32_t k = 0; k < COLOR_DIM; ++k) {
                rgbs_batch[tr * COLOR_DIM + k] = colors[g * COLOR_DIM + k];
            }
            GSPLAT_PRAGMA_UNROLL
            for (uint32_t k = 0; k < 3; ++k) {
                normals_batch[tr * 3 + k] = normals[g * 3 + k];
            }
        }
        // wait for other threads to collect the gaussians in batch
        block.sync();
        // loops through the gaussians in the current batch for this pixel
        // 0 index is the furthest back gaussian in the batch
        /**
         * ==================================================
         * BACKWARD LOOPING THROUGH PRIMITIVES
         * ==================================================
         */
        for (uint32_t t = max(0, batch_end - warp_bin_final); t < batch_size; ++t) {

            bool valid = inside;
            if (batch_end - t > bin_final) {
                valid = 0;
            }

            /**
             * ==================================================
             * Forward pass variables
             * ==================================================
             */
            S alpha;    // for the currently processed gaussian, per pixel
            S opac;     // opacity of the currently processed gaussian, per pixel
            S vis;      // visibility of the currently processed gaussian (the pure gaussian weight, not multiplied by opacity), per pixel
            S gauss_weight_3d;    // 3D gaussian weight (using the proper intersection of UV space), per pixel
            S gauss_weight_2d;    // 2D gaussian weight (using the projected 2D mean), per pixel    
            S gauss_weight;        // minimum of 3D and 2D gaussian weights, per pixel
            bool alpha_from_hit;   // the 3D weight gave alpha (surfel_alpha), per pixel

            vec2<S> s;      // normalized point of intersection on the uv, per pixel
            vec2<S> d;      // screen-space offset from the pixel to means2d
            vec3<S> h_u;    // homogeneous plane parameter for us, per pixel
            vec3<S> h_v;    // homogeneous plane parameter for vs, per pixel
            vec3<S> ray_cross;    // ray cross product, the ray of plane intersection, per pixel
            vec3<S> M_w;    // row M_w of the ray transform (gives depth z), per pixel
            S z_hit = 0.f;  // camera Z of the ray-splat hit (intersection mode)
            
            /**
             * ==================================================
             * Run through the forward pass, but only for the t-th primitive
             * ==================================================
             */
            if (valid) {
                vec3<S> xy_opac = xy_opacity_batch[t];

                opac = xy_opac.z;

                const vec3<S> M_u = M_u_batch[t];
                const vec3<S> M_v = M_v_batch[t];
                
                M_w = M_w_batch[t];

                h_u = px * M_w - M_u;
                h_v = py * M_w - M_v;

                ray_cross = glm::cross(h_u, h_v);

                // no ray_crossion
                if (ray_cross.z == 0.0)
                    valid = false;
                s = {ray_cross.x / ray_cross.z, ray_cross.y / ray_cross.z};

                // GAUSSIAN KERNEL EVALUATION
                gauss_weight_3d = s.x * s.x + s.y * s.y;
                d = {xy_opac.x - px, xy_opac.y - py};

                // 2D gaussian weight using the projected 2D mean
                gauss_weight_2d = FILTER_INV_SQUARE * (d.x * d.x + d.y * d.y);
                gauss_weight = min(gauss_weight_3d, gauss_weight_2d);
                alpha_from_hit = gauss_weight_3d <= gauss_weight_2d;

                // visibility and alpha
                const S sigma = 0.5f * gauss_weight;
                vis = __expf(-sigma);
                alpha = min(0.999f, opac * vis);  // clipped alpha

                // gaussian throw out
                if (sigma < 0.f || alpha < 1.f / 255.f) {
                    valid = false;
                }
                // the forward's rule for the hit depth (surfel_hit_depth)
                if constexpr (INTERSECTION) {
                    if (valid &&
                        !surfel_hit_depth<S>(s, M_w, alpha_from_hit, z_hit)) {
                        valid = false;
                    }
                }
            }

            // if all threads are inactive in this warp, skip this loop
            if (!warp.any(valid)) {
                continue;
            }

            // the per-pixel value the forward composited in channel k
            const auto surfel_value = [&](const uint32_t tt, const uint32_t k) {
                return is_hit_depth_channel<COLOR_DIM, INTERSECTION>(
                           k, replace_depth_channel
                       )
                           ? z_hit
                           : rgbs_batch[tt * COLOR_DIM + k];
            };

            /**
             * ==================================================
             * Gradient variables
             *
             * note: the "local" suffix means this is the gradient of a primitive for a pixel
             * in the end of the loops, we will reduce sum over all threads in the block to get the final gradient
             * ==================================================
             */
             // rgb gradients
            S v_rgb_local[COLOR_DIM] = {0.f};
            // normal gradients
            S v_normal_local[3] = {0.f};

            // ray transform gradients
            vec3<S> v_M_u_local = {0.f, 0.f, 0.f};
            vec3<S> v_M_v_local = {0.f, 0.f, 0.f};
            vec3<S> v_M_w_local = {0.f, 0.f, 0.f};
            
            // 2D mean gradients, used if 2d gaussian weight is applied
            vec2<S> v_xy_local = {0.f, 0.f};
            
            // absolute 2D mean gradients, used if 2d gaussian weight is applied
            vec2<S> v_xy_abs_local = {0.f, 0.f};

            // opacity gradients
            S v_opacity_local = 0.f;

            // gradient of the hit depth z_hit (intersection mode)
            S v_z_hit = 0.f;

            // initialize everything to 0, only set if the lane is valid
            /**
             * ==================================================
             * Calculating Derivatives w.r.t current primitive / gaussian
             * ==================================================
             */
            if (valid) {

                // gradient contribution from median depth
                if (batch_end - t == median_idx) {
                    // the median is this surfel's depth: its hit depth or its
                    // centre depth
                    if constexpr (INTERSECTION) {
                        v_z_hit += v_median;
                    } else {
                        v_rgb_local[COLOR_DIM - 1] += v_median;
                    }
                }

                /**
                 * d(img)/d(rgb) and d(img)/d(alpha)
                 */

                // Undo this surfel's attenuation to recover its prefix T.
                // potential numerical stability issue if alpha -> 1
                S ra = 1.0f / (1.0f - alpha);
                T *= ra;

                // update v_rgb for this gaussian
                // because the weight is computed as: c_i (a_i G_i) * T : T = prod{1, i-1}(1 - a_j G_j)
                // we have d(img)/d(c_i) = (a_i G_i) * T
                // where alpha_i is a_i * G_i
                const S fac = alpha * T;
                GSPLAT_PRAGMA_UNROLL
                for (uint32_t k = 0; k < COLOR_DIM; ++k) {
                    if (is_hit_depth_channel<COLOR_DIM, INTERSECTION>(
                            k, replace_depth_channel
                        )) {
                        // the forward composited the hit depth here
                        v_z_hit += fac * v_render_c[k];
                    } else {
                        v_rgb_local[k] += fac * v_render_c[k];
                    }
                }

                // d(rendered feature)/d(alpha_i) is the direct term T * c_i
                // minus the attenuation of farther entries, buffer / (1 - alpha_i).
                S v_alpha = 0.f;
                for (uint32_t k = 0; k < COLOR_DIM; ++k) {
                    v_alpha += (surfel_value(t, k) * T - buffer[k] * ra) * v_render_c[k];
                }

                /*
                * d(normal_out) / d(normal_i) and d(normal_out) / d(alpha)
                */

                // update v_normal for this gaussian
                GSPLAT_PRAGMA_UNROLL
                for (uint32_t k = 0; k < 3; ++k) {
                    v_normal_local[k] = fac * v_render_n[k];
                }


                for (uint32_t k = 0; k < 3; ++k) {
                    v_alpha += (normals_batch[t * 3 + k] * T - buffer_normals[k] * ra) * v_render_n[k];
                }

                /*
                * d(alpha_out) / d(alpha)
                */
                v_alpha += T_final * ra * v_render_a;

                // adjust the alpha gradients by background color
                // this prevents the background rendered in the fwd pass being considered as inaccuracies in primitives
                // this allows us to swtich background colors to prevent overfitting to particular backgrounds i.e. black
                if (backgrounds != nullptr) {
                    S accum = 0.f;
                    GSPLAT_PRAGMA_UNROLL
                    for (uint32_t k = 0; k < COLOR_DIM; ++k) {
                        accum += backgrounds[k] * v_render_c[k];
                    }
                    v_alpha += -T_final * ra * accum;
                }

                // contribution from distortion
                if (v_render_distort != nullptr) {
                    // centre depth (the distortion never uses the hit depth)
                    S depth = rgbs_batch[t * COLOR_DIM + COLOR_DIM - 1];
                    S dl_dw =
                        2.0f *
                        (2.0f * (depth * accum_w_buffer - accum_d_buffer) +
                         (accum_d - depth * accum_w));
                    // df / d(alpha)
                    v_alpha += (dl_dw * T - distort_buffer * ra) * v_distort;
                    accum_d_buffer -= fac * depth;
                    accum_w_buffer -= fac;
                    distort_buffer += dl_dw * fac;
                    // df / d(depth). put it in the centre depth channel of v_rgb
                    v_rgb_local[COLOR_DIM - 1] +=
                        2.0f * fac * (2.0f - 2.0f * T - accum_w + fac) *
                        v_distort;
                }

                /** ==================================================
                 * 2DGS backward pass: compute gradients of d_out / d_G_i and d_G_i w.r.t geometry parameters
                 * ==================================================
                 */
                // backward through the projective transform from the gradient
                // of the intersection s = (u, v) to the ray transform
                // @see rasterize_to_pixels_2dgs_fwd.cu to understand what is going on here
                const auto backward_s = [&](const vec2<S> v_s) {
                    const S v_sx_pz = v_s.x / ray_cross.z;
                    const S v_sy_pz = v_s.y / ray_cross.z;
                    const vec3<S> v_ray_cross = {
                        v_sx_pz, v_sy_pz, -(v_sx_pz * s.x + v_sy_pz * s.y)
                    };
                    const vec3<S> v_h_u = glm::cross(h_v, v_ray_cross);
                    const vec3<S> v_h_v = glm::cross(v_ray_cross, h_u);

                    // derivative of ray-primitive intersection uv coordinates w.r.t. transformation (geometry) coefficients
                    v_M_u_local = {-v_h_u.x, -v_h_u.y, -v_h_u.z};
                    v_M_v_local = {-v_h_v.x, -v_h_v.y, -v_h_v.z};
                    v_M_w_local = {
                        px * v_h_u.x + py * v_h_v.x,
                        px * v_h_u.y + py * v_h_v.y,
                        px * v_h_u.z + py * v_h_v.z
                    };
                };
                // gradient of s through alpha; the intersection mode adds the
                // hit depth's below before going through the projective transform
                vec2<S> v_s = {0.f, 0.f};
                if (opac * vis <= 0.999f) {
                    // d(a_i * G_i) / d(G_i) = a_i
                    const S v_G = opac * v_alpha;

                    // case 1: in the forward pass, the proper ray-primitive intersection is used
                    if (alpha_from_hit) {

                        // derivative of G_i w.r.t. ray-primitive intersection uv coordinates
                        v_s = {v_G * -vis * s.x, v_G * -vis * s.y};
                        if constexpr (!INTERSECTION) {
                            backward_s(v_s);
                        }

                    // case 2: in the forward pass, the 2D gaussian projected gaussian weight is used
                    } else {
                        // computing the derivative of G_i w.r.t. 2d projected gaussian parameters (trivial)
                        const S v_G_ddelx = -vis * FILTER_INV_SQUARE * d.x;
                        const S v_G_ddely = -vis * FILTER_INV_SQUARE * d.y;
                        v_xy_local = {v_G * v_G_ddelx, v_G * v_G_ddely};
                        if (v_means2d_abs != nullptr) {
                            v_xy_abs_local = {
                                abs(v_xy_local.x), abs(v_xy_local.y)
                            };
                        }
                    }
                    v_opacity_local = vis * v_alpha;
                }

                // the gradient of z_hit, whether or not alpha was clamped
                // (surfel_hit_depth_vjp); s then goes through the projective
                // transform once, with alpha's part
                if constexpr (INTERSECTION) {
                    vec3<S> v_M_w_hit = {0.f, 0.f, 0.f};
                    surfel_hit_depth_vjp<S>(
                        s, M_w, alpha_from_hit, v_z_hit, v_s, v_M_w_hit
                    );
                    if (alpha_from_hit) {
                        backward_s(v_s); // sets v_M_u/v/w_local
                    }
                    v_M_w_local += v_M_w_hit;
                }

                /**
                 * Update the cumulative "later" gaussian contributions, used in derivatives of render with respect to alphas
                 */
                GSPLAT_PRAGMA_UNROLL
                for (uint32_t k = 0; k < COLOR_DIM; ++k) {
                    buffer[k] += surfel_value(t, k) * fac;
                }

                /**
                 * Update the cumulative "later" gaussian contributions, used in derivatives of output normals w.r.t. alphas
                 */
                GSPLAT_PRAGMA_UNROLL
                for (uint32_t k = 0; k < 3; ++k) {
                    buffer_normals[k] += normals_batch[t * 3 + k] * fac;
                }
            }

            /**
             * ==================================================
             * Warp-level reduction to compute the sum of the gradients for each gaussian
             * ==================================================
             */
            warpSum<COLOR_DIM, S>(v_rgb_local, warp);
            warpSum<3, S>(v_normal_local, warp);
            warpSum<decltype(warp), S>(v_xy_local, warp);
            warpSum<decltype(warp), S>(v_M_u_local, warp);
            warpSum<decltype(warp), S>(v_M_v_local, warp);
            warpSum<decltype(warp), S>(v_M_w_local, warp);
            if (v_means2d_abs != nullptr) {
                warpSum<decltype(warp), S>(v_xy_abs_local, warp);
            }
            warpSum<decltype(warp), S>(v_opacity_local, warp);
            int32_t g = id_batch[t]; // flatten index in [C * N] or [nnz]

            /**
             * ==================================================
             * Write the gradients to the global memory
             * ==================================================
             */
            if (warp.thread_rank() == 0) {
                S *v_rgb_ptr = (S *)(v_colors) + COLOR_DIM * g;
                GSPLAT_PRAGMA_UNROLL
                for (uint32_t k = 0; k < COLOR_DIM; ++k) {
                    gpuAtomicAdd(v_rgb_ptr + k, v_rgb_local[k]);
                }

                S *v_normal_ptr = (S *)(v_normals) + 3 * g;
                GSPLAT_PRAGMA_UNROLL
                for (uint32_t k = 0; k < 3; ++k) {
                    gpuAtomicAdd(v_normal_ptr + k, v_normal_local[k]);
                }

                S *v_ray_transforms_ptr = (S *)(v_ray_transforms) + 9 * g;
                gpuAtomicAdd(v_ray_transforms_ptr, v_M_u_local.x);
                gpuAtomicAdd(v_ray_transforms_ptr + 1, v_M_u_local.y);
                gpuAtomicAdd(v_ray_transforms_ptr + 2, v_M_u_local.z);
                gpuAtomicAdd(v_ray_transforms_ptr + 3, v_M_v_local.x);
                gpuAtomicAdd(v_ray_transforms_ptr + 4, v_M_v_local.y);
                gpuAtomicAdd(v_ray_transforms_ptr + 5, v_M_v_local.z);
                gpuAtomicAdd(v_ray_transforms_ptr + 6, v_M_w_local.x);
                gpuAtomicAdd(v_ray_transforms_ptr + 7, v_M_w_local.y);
                gpuAtomicAdd(v_ray_transforms_ptr + 8, v_M_w_local.z);

                S *v_xy_ptr = (S *)(v_means2d) + 2 * g;
                gpuAtomicAdd(v_xy_ptr, v_xy_local.x);
                gpuAtomicAdd(v_xy_ptr + 1, v_xy_local.y);

                if (v_means2d_abs != nullptr) {
                    S *v_xy_abs_ptr = (S *)(v_means2d_abs) + 2 * g;
                    gpuAtomicAdd(v_xy_abs_ptr, v_xy_abs_local.x);
                    gpuAtomicAdd(v_xy_abs_ptr + 1, v_xy_abs_local.y);
                }

                gpuAtomicAdd(v_opacities + g, v_opacity_local);
            }
        }
    }
}

template <uint32_t CDIM>
std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
call_kernel_with_dim(
    // Gaussian parameters
    const torch::Tensor &means2d,   // [C, N, 2] or [nnz, 2]
    const torch::Tensor &ray_transforms,    // [C, N, 3, 3] or [nnz, 3, 3]
    const torch::Tensor &colors,    // [C, N, 3] or [nnz, 3]
    const torch::Tensor &opacities, // [C, N] or [nnz]
    const torch::Tensor &normals,   // [C, N, 3] or [nnz, 3]
    const at::optional<torch::Tensor> &backgrounds, // [C, 3]
    const at::optional<torch::Tensor> &masks, // [C, tile_height, tile_width]
    // image size
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    // ray_crossions
    const torch::Tensor &tile_offsets, // [C, tile_height, tile_width]
    const torch::Tensor &flatten_ids,  // [n_isects]
    // forward outputs
    const torch::Tensor
        &render_colors, // [C, image_height, image_width, COLOR_DIM]
    const torch::Tensor &render_alphas, // [C, image_height, image_width, 1]
    const torch::Tensor &last_ids,      // [C, image_height, image_width]
    const torch::Tensor &median_ids,    // [C, image_height, image_width]
    // gradients of outputs
    const torch::Tensor &v_render_colors,  // [C, image_height, image_width, 3]
    const torch::Tensor &v_render_alphas,  // [C, image_height, image_width, 1]
    const torch::Tensor &v_render_normals, // [C, image_height, image_width, 3]
    const torch::Tensor &v_render_distort, // [C, image_height, image_width, 1]
    const torch::Tensor &v_render_median,  // [C, image_height, image_width, 1]
    // options
    bool absgrad,
    // depth (raster_alpha_2dgs.cuh), as in the forward, and the forward's
    // centre-depth moment (intersection mode only)
    const bool intersection,
    const bool replace_depth_channel,
    const at::optional<torch::Tensor> &center_depth_moment // [C, image_height, image_width, 1]
) {

    GSPLAT_DEVICE_GUARD(means2d);
    GSPLAT_CHECK_INPUT(means2d);
    GSPLAT_CHECK_INPUT(ray_transforms);
    GSPLAT_CHECK_INPUT(colors);
    GSPLAT_CHECK_INPUT(opacities);
    GSPLAT_CHECK_INPUT(normals);
    GSPLAT_CHECK_INPUT(tile_offsets);
    GSPLAT_CHECK_INPUT(flatten_ids);
    GSPLAT_CHECK_INPUT(render_colors);
    GSPLAT_CHECK_INPUT(render_alphas);
    GSPLAT_CHECK_INPUT(last_ids);
    GSPLAT_CHECK_INPUT(median_ids);
    GSPLAT_CHECK_INPUT(v_render_colors);
    GSPLAT_CHECK_INPUT(v_render_alphas);
    GSPLAT_CHECK_INPUT(v_render_normals);
    GSPLAT_CHECK_INPUT(v_render_distort);
    GSPLAT_CHECK_INPUT(v_render_median);
    if (backgrounds.has_value()) {
        GSPLAT_CHECK_INPUT(backgrounds.value());
    }
    if (masks.has_value()) {
        GSPLAT_CHECK_INPUT(masks.value());
    }
    // The intersection mode's distortion backward reads the moment the forward
    // kept; without it its gradient would silently be lost.
    TORCH_CHECK(
        center_depth_moment.has_value() == intersection,
        "the centre-depth moment of the forward is needed in, and only in, the "
        "intersection mode"
    );
    if (intersection) {
        GSPLAT_CHECK_INPUT(center_depth_moment.value());
        TORCH_CHECK(
            center_depth_moment.value().sizes() == render_alphas.sizes(),
            "center_depth_moment must have the shape of render_alphas"
        );
    }

    bool packed = means2d.dim() == 2;

    uint32_t C = tile_offsets.size(0);         // number of cameras
    uint32_t N = packed ? 0 : means2d.size(1); // number of gaussians
    uint32_t n_isects = flatten_ids.size(0);
    uint32_t COLOR_DIM = colors.size(-1);
    uint32_t tile_height = tile_offsets.size(1);
    uint32_t tile_width = tile_offsets.size(2);

    // Each block covers a tile on the image. In total there are
    // C * tile_height * tile_width blocks.
    dim3 threads = {tile_size, tile_size, 1};
    dim3 blocks = {C, tile_height, tile_width};

    torch::Tensor v_means2d = torch::zeros_like(means2d);
    torch::Tensor v_ray_transforms = torch::zeros_like(ray_transforms);
    torch::Tensor v_colors = torch::zeros_like(colors);
    torch::Tensor v_normals = torch::zeros_like(normals);
    torch::Tensor v_opacities = torch::zeros_like(opacities);
    torch::Tensor v_means2d_abs;
    if (absgrad) {
        v_means2d_abs = torch::zeros_like(means2d);
    }

    if (n_isects) {
        const uint32_t shared_mem =
            tile_size * tile_size *
            (sizeof(int32_t) + sizeof(vec3<float>) + sizeof(vec3<float>) +
             sizeof(vec3<float>) + sizeof(vec3<float>) +
             sizeof(float) * COLOR_DIM + sizeof(float) * 3);
        at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();

        const auto kernel =
            intersection
                ? rasterize_to_pixels_bwd_2dgs_kernel<CDIM, float, true>
                : rasterize_to_pixels_bwd_2dgs_kernel<CDIM, float, false>;
        if (cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_mem
            ) != cudaSuccess) {
            AT_ERROR(
                "Failed to set maximum shared memory size (requested ",
                shared_mem,
                " bytes), try lowering tile_size."
            );
        }
        kernel<<<blocks, threads, shared_mem, stream>>>(
                C,
                N,
                n_isects,
                packed,
                reinterpret_cast<vec2<float> *>(means2d.data_ptr<float>()),
                ray_transforms.data_ptr<float>(),
                colors.data_ptr<float>(),
                normals.data_ptr<float>(),
                opacities.data_ptr<float>(),
                backgrounds.has_value() ? backgrounds.value().data_ptr<float>()
                                        : nullptr,
                masks.has_value() ? masks.value().data_ptr<bool>() : nullptr,
                image_width,
                image_height,
                tile_size,
                tile_width,
                tile_height,
                tile_offsets.data_ptr<int32_t>(),
                flatten_ids.data_ptr<int32_t>(),
                replace_depth_channel,
                render_colors.data_ptr<float>(),
                render_alphas.data_ptr<float>(),
                last_ids.data_ptr<int32_t>(),
                median_ids.data_ptr<int32_t>(),
                intersection ? center_depth_moment.value().data_ptr<float>()
                             : nullptr,
                v_render_colors.data_ptr<float>(),
                v_render_alphas.data_ptr<float>(),
                v_render_normals.data_ptr<float>(),
                v_render_distort.data_ptr<float>(),
                v_render_median.data_ptr<float>(),
                absgrad ? reinterpret_cast<vec2<float> *>(
                              v_means2d_abs.data_ptr<float>()
                          )
                        : nullptr,
                reinterpret_cast<vec2<float> *>(v_means2d.data_ptr<float>()),
                v_ray_transforms.data_ptr<float>(),
                v_colors.data_ptr<float>(),
                v_opacities.data_ptr<float>(),
                v_normals.data_ptr<float>()
            );
    }

    // The densification gradient is the image-space gradient of the surfel
    // centre: the gradient of the third column K (R p_k + t) of the ray transform (x, y of K mean_c)
    // times the camera depth mean_c.z. Read it only after every tile has
    // accumulated v_ray_transforms. A zero translation gradient stays zero even
    // where the depth is not finite: projection leaves culled rows unwritten.
    const torch::Tensor v_translation =
        v_ray_transforms.select(-1, 2).narrow(-1, 0, 2); // [..., 0:2, 2]
    const torch::Tensor depth =
        ray_transforms.select(-1, 2).narrow(-1, 2, 1); // [..., 2:3, 2]
    torch::Tensor v_densify = v_translation * depth;
    v_densify.masked_fill_(v_translation == 0, 0.0f);

    return std::make_tuple(
        v_means2d_abs,
        v_means2d,
        v_ray_transforms,
        v_colors,
        v_opacities,
        v_normals,
        v_densify
    );
}

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
rasterize_to_pixels_bwd_2dgs_tensor(
    // Gaussian parameters
    const torch::Tensor &means2d,   // [C, N, 2] or [nnz, 2]
    const torch::Tensor &ray_transforms,    // [C, N, 3, 3] or [nnz, 3, 3]
    const torch::Tensor &colors,    // [C, N, 3] or [nnz, 3]
    const torch::Tensor &opacities, // [C, N] or [nnz]
    const torch::Tensor &normals,   // [C, N, 3] or [nnz, 3]
    const at::optional<torch::Tensor> &backgrounds, // [C, 3]
    const at::optional<torch::Tensor> &masks, // [C, tile_height, tile_width]
    // image size
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    // ray_crossions
    const torch::Tensor &tile_offsets, // [C, tile_height, tile_width]
    const torch::Tensor &flatten_ids,  // [n_isects]
    // forward outputs
    const torch::Tensor
        &render_colors, // [C, image_height, image_width, COLOR_DIM]
    const torch::Tensor &render_alphas, // [C, image_height, image_width, 1]
    const torch::Tensor &last_ids,      // [C, image_height, image_width]
    const torch::Tensor &median_ids,    // [C, image_height, image_width]
    // gradients of outputs
    const torch::Tensor &v_render_colors,  // [C, image_height, image_width, 3]
    const torch::Tensor &v_render_alphas,  // [C, image_height, image_width, 1]
    const torch::Tensor &v_render_normals, // [C, image_height, image_width, 3]
    const torch::Tensor &v_render_distort, // [C, image_height, image_width, 1]
    const torch::Tensor &v_render_median,  // [C, image_height, image_width, 1]
    // options
    bool absgrad,
    // depth, as passed to the forward, and the forward's centre-depth moment
    // (intersection mode only)
    const bool intersection_depth,
    const bool replace_depth_channel,
    const at::optional<torch::Tensor> &center_depth_moment // [C, image_height, image_width, 1]
) {

    GSPLAT_CHECK_INPUT(colors);
    uint32_t COLOR_DIM = colors.size(-1);
    TORCH_CHECK(
        intersection_depth || !replace_depth_channel,
        "replace_depth_channel needs intersection_depth"
    );

#define __GS__CALL_(N)                                                         \
    case N:                                                                    \
        return call_kernel_with_dim<N>(                                        \
            means2d,                                                           \
            ray_transforms,                                                            \
            colors,                                                            \
            opacities,                                                         \
            normals,                                                           \
            backgrounds,                                                       \
            masks,                                                             \
            image_width,                                                       \
            image_height,                                                      \
            tile_size,                                                         \
            tile_offsets,                                                      \
            flatten_ids,                                                       \
            render_colors,                                                     \
            render_alphas,                                                     \
            last_ids,                                                          \
            median_ids,                                                        \
            v_render_colors,                                                   \
            v_render_alphas,                                                   \
            v_render_normals,                                                  \
            v_render_distort,                                                  \
            v_render_median,                                                   \
            absgrad,                                                           \
            intersection_depth,                                                \
            replace_depth_channel,                                             \
            center_depth_moment                                                \
        );

    switch (COLOR_DIM) {
        __GS__CALL_(1)
        __GS__CALL_(2)
        __GS__CALL_(3)
        __GS__CALL_(4)
        __GS__CALL_(5)
        __GS__CALL_(8)
        __GS__CALL_(9)
        __GS__CALL_(16)
        __GS__CALL_(17)
        __GS__CALL_(32)
        __GS__CALL_(33)
        __GS__CALL_(64)
        __GS__CALL_(65)
        __GS__CALL_(128)
        __GS__CALL_(129)
        __GS__CALL_(256)
        __GS__CALL_(257)
        __GS__CALL_(512)
        __GS__CALL_(513)
    default:
        AT_ERROR("Unsupported number of channels: ", COLOR_DIM);
    }
}

} // namespace gsplat