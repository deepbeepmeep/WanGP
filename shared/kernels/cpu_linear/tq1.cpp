// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Independent TQ1_0 extension to the CPU linear ABI. The GPU and CPU apply the same input rotation.
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

struct Weight {
    const uint8_t *data;
    const void *scales;
    float *out;
    int64_t n;
    int32_t format, type;
    float scale;
    int32_t reserved;
};
struct LinearJob {
    const float *x;
    int64_t rows, k;
    Weight weight;
    int32_t threads, status;
};

// Extract eight signed trits in parallel. Each step discards the low byte's carry before multiplying again.
static inline __m256 next8(__m256i &v) {
    v = _mm256_add_epi32(v, _mm256_add_epi32(v, v));
    const __m256i q = _mm256_sub_epi32(_mm256_srli_epi32(v, 8), _mm256_set1_epi32(1));
    v = _mm256_and_si256(v, _mm256_set1_epi32(255));
    return _mm256_cvtepi32_ps(q);
}

static inline __m256i load8(const uint8_t *p) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
}

static inline void decode(const uint8_t *p, float *u) {
    for (int j = 0; j < 32; j += 8) {
        __m256i v = load8(p + j);
        for (int t = 0; t < 5; t++) _mm256_store_ps(u + t * 32 + j, next8(v));
    }
    for (int j = 0; j < 16; j += 8) {
        __m256i v = load8(p + 32 + j);
        for (int t = 0; t < 5; t++) _mm256_store_ps(u + 160 + t * 16 + j, next8(v));
    }
    int tail;
    memcpy(&tail, p + 48, 4);
    __m256i t = _mm256_cvtepu8_epi32(_mm_set1_epi32(tail));
    t = _mm256_and_si256(_mm256_mullo_epi32(t, _mm256_setr_epi32(1,1,1,1,3,3,3,3)), _mm256_set1_epi32(255));
    _mm256_store_ps(u + 240, next8(t));
    next8(t);
    _mm256_store_ps(u + 248, next8(t));
}

static inline float dot(const float *u, const float *x) {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (int j = 0; j < 256; j += 32) {
        a = _mm256_fmadd_ps(_mm256_load_ps(u+j), _mm256_loadu_ps(x+j), a);
        b = _mm256_fmadd_ps(_mm256_load_ps(u+j+8), _mm256_loadu_ps(x+j+8), b);
        c = _mm256_fmadd_ps(_mm256_load_ps(u+j+16), _mm256_loadu_ps(x+j+16), c);
        d = _mm256_fmadd_ps(_mm256_load_ps(u+j+24), _mm256_loadu_ps(x+j+24), d);
    }
    a = _mm256_add_ps(_mm256_add_ps(a,b), _mm256_add_ps(c,d));
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

API int cpu_linear(const float *x, int64_t rows, int64_t k, int count, const Weight *weights, int threads) {
    if (count != 1 || weights->type != 34 || weights->format || k <= 0 || k % 256 || rows <= 0 || weights->n <= 0) return 1;
    const Weight &w = *weights;
    threads = std::max(1, std::min(int(w.n), threads));
    auto compute = [&](int worker) {
        alignas(32) float u[256];
        for (int64_t j = w.n * worker / threads; j < w.n * (worker+1) / threads; j++) {
            const uint8_t *p = w.data + j * (k / 256) * 54;
            for (int64_t i = 0; i < k; i += 256, p += 54) {
                decode(p, u);
                uint16_t scale;
                memcpy(&scale, p + 52, sizeof(scale));
                float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(scale)));
                for (int64_t r = 0; r < rows; r++) {
                    float &y = w.out[r * w.n + j];
                    y = (i ? y : 0.f) + d * dot(u, x + r*k + i);
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; i++) pool.emplace_back(compute, i);
    compute(0);
    for (auto &worker : pool) worker.join();
    return 0;
}

API int cpu_linear_server_job(void *ptr) {
    LinearJob &job = *static_cast<LinearJob*>(ptr);
    job.status = cpu_linear(job.x, job.rows, job.k, 1, &job.weight, job.threads);
    return 1;
}

