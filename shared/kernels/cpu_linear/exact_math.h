// Copyright (c) 2026 DeepBeepMeep. See LICENSE-WanGP.txt (GGUF kernels) / WanGP Community License 2.0, see LICENSE.txt (WanGP).
// exp for the SwiGLU of the precise routed experts, the same bits on every GPU and on a CPU: float64 arithmetic written as explicit fused multiply-adds
// (nothing is left for a compiler to contract or reorder), the result rounded to float32 once. This file exists twice, byte for byte: in the GGUF kernels
// (csrc/exact_math.h, the GPU's precise kernels of routed_exact.cuh) and in WanGP (shared/kernels/cpu_linear/exact_math.h, the CPU's kernels of the experts
// that have no GPU copy). Change both together: a token's result must not depend on where an expert is computed.
// Accuracy: the float32 nearest to exp(x) but for about one input in a billion (float64 error below 2e-16).
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define WGP_EXACT_INLINE __host__ __device__ __forceinline__
#define WGP_EXACT_FMA(a, b, c) fma(a, b, c)
#define WGP_EXACT_FLOOR(a) floor(a)
#else
#include <immintrin.h>
#define WGP_EXACT_INLINE static inline
#define WGP_EXACT_FMA(a, b, c) _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
#define WGP_EXACT_FLOOR(a) _mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(a)))
#endif

WGP_EXACT_INLINE float wgp_exact_expf(float value) {
    if (!(value < 88.75f)) return value != value ? value : (float)HUGE_VAL;  // above the largest float32 exp, or NaN
    if (value < -104.0f) return 0.0f;                                         // below half the smallest subnormal
    const double x = (double)value;
    const double k = WGP_EXACT_FLOOR(WGP_EXACT_FMA(x, 0x1.71547652b82fep+0, 0.5));  // the integer nearest to x / ln 2
    double r = WGP_EXACT_FMA(k, -0x1.62e42fee00000p-1, x);                    // x - k ln 2, ln 2 in two parts
    r = WGP_EXACT_FMA(k, -0x1.a39ef35793c76p-33, r);
    double p = 1.0 / 6227020800.0;                                            // exp(r), |r| <= 0.347: its series to r^13 / 13!
    p = WGP_EXACT_FMA(p, r, 1.0 / 479001600.0);
    p = WGP_EXACT_FMA(p, r, 1.0 / 39916800.0);
    p = WGP_EXACT_FMA(p, r, 1.0 / 3628800.0);
    p = WGP_EXACT_FMA(p, r, 1.0 / 362880.0);
    p = WGP_EXACT_FMA(p, r, 1.0 / 40320.0);
    p = WGP_EXACT_FMA(p, r, 1.0 / 5040.0);
    p = WGP_EXACT_FMA(p, r, 1.0 / 720.0);
    p = WGP_EXACT_FMA(p, r, 1.0 / 120.0);
    p = WGP_EXACT_FMA(p, r, 1.0 / 24.0);
    p = WGP_EXACT_FMA(p, r, 1.0 / 6.0);
    p = WGP_EXACT_FMA(p, r, 0.5);
    p = WGP_EXACT_FMA(p, r, 1.0);
    p = WGP_EXACT_FMA(p, r, 1.0);
    const uint64_t bits = (uint64_t)((int64_t)k + 1023) << 52;                // 2^k, k in [-151, 129]
    double scale;
    memcpy(&scale, &bits, sizeof(scale));
    return (float)(p * scale);
}
