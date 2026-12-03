#pragma once

#include <cmath>
#include <climits>
#include <cstdint>

namespace gsplat {

constexpr float FILTER_INV_SQUARE = 2.0f;

// The image of s^2+t^2 <= tau2 is an ellipse if its depth has one sign.
// xx, xy and yy are the entries of its shape matrix (squared pixel units).
struct SurfelEllipse {
    double x, y, xx, xy, yy;
};

template <typename V>
__device__ inline bool project_surfel_disk(
    const V &u, const V &v, const V &w, double tau2, SurfelEllipse &e
) {
    const double z = w[2];
    if (!(z > 0.0)) return false;
    const double gx = double(w[0]) / z, gy = double(w[1]) / z;
    const double h = 1.0 - tau2 * (gx * gx + gy * gy);
    if (!(h > 1e-8)) return false; // crosses or grazes the camera plane

    // In coordinates relative to the projected surfel origin, the map is
    // J * [s,t] / (1 + gx*s + gy*t). Completing the square gives E below.
    const double x = double(u[2]) / z, y = double(v[2]) / z;
    const double ax = double(u[0]) / z - x * gx, ay = double(u[1]) / z - x * gy;
    const double bx = double(v[0]) / z - y * gx, by = double(v[1]) / z - y * gy;
    const double k = tau2 / h;
    const double dx = -k * (ax * gx + ay * gy);
    const double dy = -k * (bx * gx + by * gy);
    e = {x + dx, y + dy, k * (ax * ax + ay * ay) + dx * dx,
         k * (ax * bx + ay * by) + dx * dy, k * (bx * bx + by * by) + dy * dy};
    return isfinite(e.x) && isfinite(e.y) && isfinite(e.xx) &&
           isfinite(e.xy) && isfinite(e.yy);
}

// Projection has no opacity input. Bound the largest accepted footprint for
// opacity <= 1 (2*log(255), rounded up), including the screen-space filter.
template <typename V, typename P>
__device__ inline int32_t surfel_tile_radius(
    const V &u, const V &v, const V &w, const P &mean, int width, int height
) {
    constexpr double tau2 = 11.083;
    const double viewport = fmax(fmax(fabs(double(mean.x)), fabs(width - double(mean.x))),
                                 fmax(fabs(double(mean.y)), fabs(height - double(mean.y)))) + 1.0;
    SurfelEllipse e;
    double radius = viewport;
    if (project_surfel_disk(u, v, w, tau2, e)) {
        radius = fmax(sqrt(tau2 / FILTER_INV_SQUARE), fmax(fabs(e.x - mean.x) + sqrt(e.xx),
                                              fabs(e.y - mean.y) + sqrt(e.yy)));
    }
    return static_cast<int32_t>(fmin(ceil(radius), double(INT_MAX)));
}

} // namespace gsplat
