#ifndef GSPLAT_RASTER_CHANNELS_H
#define GSPLAT_RASTER_CHANNELS_H

#include <cstdint>
#include <vector>

// Keep the compiled channel sizes shared by the 3DGS and 2DGS dispatchers.
#define GSPLAT_FOR_EACH_RASTER_CHANNEL(M) \
    M(1)                               \
    M(2)                               \
    M(3)                               \
    M(4)                               \
    M(5)                               \
    M(6)                               \
    M(7)                               \
    M(8)                               \
    M(9)                               \
    M(16)                              \
    M(32)                              \
    M(64)

#define GSPLAT_RASTER_CHANNEL_VALUE(N) N,

namespace gsplat {

inline std::vector<std::int64_t> raster_supported_channels() {
    return {GSPLAT_FOR_EACH_RASTER_CHANNEL(GSPLAT_RASTER_CHANNEL_VALUE)};
}

} // namespace gsplat

#undef GSPLAT_RASTER_CHANNEL_VALUE

#endif // GSPLAT_RASTER_CHANNELS_H
