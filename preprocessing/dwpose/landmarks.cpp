// Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// cl /LD /O2 /MD landmarks.cpp /link /OUT:landmarks_win_amd64.dll
// c++ -O3 -fPIC -shared landmarks.cpp -o landmarks.so
#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

// OpenCV LINE_8 filled circles for face (3) and finger (4) joints. Points
// of one colour are submitted in one call. The hand edges still use OpenCV.
extern "C" EXPORT void draw_landmarks(uint8_t *image, int height, int width, const int32_t *xy,
                                      size_t count, int radius, uint8_t c0, uint8_t c1, uint8_t c2) {
    constexpr int spans[][5] = {{3, 2, 2, 0, 0}, {4, 3, 3, 2, 0}};
    if (radius != 3 && radius != 4) return;
    const auto &span = spans[radius - 3];
    for (size_t i = 0; i < count; ++i, xy += 2) {
        const int x = xy[0], y = xy[1];
        if (x <= 0 || y <= 0 || x - radius >= width || y - radius >= height) continue;
        for (int dy = -radius; dy <= radius; ++dy) {
            const int64_t row = int64_t(y) + dy;
            if (row < 0 || row >= height) continue;
            const int dx = span[dy < 0 ? -dy : dy];
            const int left = x < dx ? 0 : x - dx;
            const int right = x >= width - dx ? width - 1 : x + dx;
            if (left > right) continue;
            uint8_t *dst = image + 3 * (row * width + left);
            for (int j = left; j <= right; ++j, dst += 3) {
                dst[0] = c0;
                dst[1] = c1;
                dst[2] = c2;
            }
        }
    }
}
