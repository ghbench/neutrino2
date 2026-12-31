#pragma once

// Standalone CPU kernel library for Neutrino-2 (FERMV510 + FERMSPC1).
// Mirrors neutrino2_cuda_kernels.cuh using the same N2_* model-dimension macros.
// Runtime-dispatched AVX2+FMA dot products with portable scalar fallback and
// OpenMP parallelism (zero external DLL dependencies when linked statically).

#include "fermion_v51.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define N2_CPU_X86_RUNTIME_SIMD 1
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define N2_CPU_STATIC_AVX2 1
#endif

#ifndef N2_HIDDEN
#define N2_HIDDEN 2304
#endif
#ifndef N2_N_LAYERS
#define N2_N_LAYERS 24
#endif
#ifndef N2_N_HEADS
#define N2_N_HEADS 24
#endif
#ifndef N2_N_KV_HEADS
#define N2_N_KV_HEADS 8
#endif
#ifndef N2_HEAD_DIM
#define N2_HEAD_DIM 128
#endif
#ifndef N2_Q_DIM
#define N2_Q_DIM (N2_N_HEADS * N2_HEAD_DIM)
#endif
#ifndef N2_KV_DIM
#define N2_KV_DIM (N2_N_KV_HEADS * N2_HEAD_DIM)
#endif
#ifndef N2_GQA_RATIO
#define N2_GQA_RATIO (N2_N_HEADS / N2_N_KV_HEADS)
#endif
#ifndef N2_N_EXPERTS
#define N2_N_EXPERTS 128
#endif
#ifndef N2_TOP_K
#define N2_TOP_K 8
#endif
#ifndef N2_INTER_DIM
#define N2_INTER_DIM 1152
#endif
#ifndef N2_VOCAB_SIZE
#define N2_VOCAB_SIZE 200058
#endif
#ifndef N2_SLIDING_WINDOW
#define N2_SLIDING_WINDOW 1024
#endif
#ifndef N2_SLIDING_MASK
#define N2_SLIDING_MASK (N2_SLIDING_WINDOW - 1)
#endif
#ifndef N2_ATTN_RES_BLOCK
#define N2_ATTN_RES_BLOCK 6
#endif
#ifndef N2_RPB_RANK
#define N2_RPB_RANK 16
#endif
#ifndef N2_REL_EXTENT
#define N2_REL_EXTENT 1024
#endif
#ifndef N2_DRAFT_LAYERS
#define N2_DRAFT_LAYERS 3
#endif
#ifndef N2_DRAFT_INTER
#define N2_DRAFT_INTER 9216
#endif
#ifndef N2_DRAFT_MAX_STEPS
#define N2_DRAFT_MAX_STEPS 8
#endif

namespace n2_cpu {

constexpr int HIDDEN = N2_HIDDEN;
constexpr int N_LAYERS = N2_N_LAYERS;
constexpr int N_HEADS = N2_N_HEADS;
constexpr int N_KV_HEADS = N2_N_KV_HEADS;
constexpr int HEAD_DIM = N2_HEAD_DIM;
constexpr int Q_DIM = N2_Q_DIM;
constexpr int KV_DIM = N2_KV_DIM;
constexpr int GQA_RATIO = N2_GQA_RATIO;
constexpr int N_EXPERTS = N2_N_EXPERTS;
constexpr int TOP_K = N2_TOP_K;
constexpr int INTER_DIM = N2_INTER_DIM;
constexpr int VOCAB_SIZE = N2_VOCAB_SIZE;
constexpr int SLIDING_WINDOW = N2_SLIDING_WINDOW;
constexpr int SLIDING_MASK = N2_SLIDING_MASK;
constexpr int ATTN_RES_BLOCK = N2_ATTN_RES_BLOCK;
constexpr int D_REL = N2_RPB_RANK;
constexpr int REL_EXTENT = N2_REL_EXTENT;
constexpr int DRAFT_LAYERS = N2_DRAFT_LAYERS;
constexpr int DRAFT_INTER = N2_DRAFT_INTER;
constexpr int DRAFT_MAX_STEPS = N2_DRAFT_MAX_STEPS;
constexpr int DRAFT_WIN[DRAFT_LAYERS] = {1024, 8192, 1024};

constexpr float RMS_EPS = 1e-6f;
constexpr float ROPE_THETA = 1000000.0f;
constexpr float ROUTE_SCALE = 8.0f;
constexpr float MLP_GATE_CAP = 4.0f;
constexpr float MLP_UP_CAP = 25.0f;
constexpr float LOGIT_CAP = 30.0f;
constexpr float QK_L2_CLIP = 22.627417f;
constexpr float RPB_L2_CLIP = 8.0f;
constexpr float LOG_SCALE_ALPHA = 0.1f;
constexpr float LOG_SCALE_N_FLOOR = 8192.0f;

inline bool is_boundary_layer(int li) {
    return (li % ATTN_RES_BLOCK) == 0;
}

inline bool is_local_layer(int li) {
    return (li != 5 && li != 11 && li != 17 && li != 23);
}

inline bool is_local_cache_pass(int p) {
    return (p != 5 && p != 11 && p != 17 && p != 23 && p != 29 && p != 35 && p != 41 && p != 47);
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline float dot_f32_scalar(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void dot4_f32_scalar(const float* w, const float* x0, const float* x1, const float* x2, const float* x3, int n, float out[4]) {
    out[0] = dot_f32_scalar(w, x0, n);
    out[1] = dot_f32_scalar(w, x1, n);
    out[2] = dot_f32_scalar(w, x2, n);
    out[3] = dot_f32_scalar(w, x3, n);
}

#if defined(N2_CPU_X86_RUNTIME_SIMD)
inline bool cpu_has_avx2_fma() {
    static const bool supported = []() -> bool {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return supported;
}

static __attribute__((noinline, target("avx2,fma"))) float dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), sum1);
    }
    for (; i + 7 < n; i += 8) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
    }
    sum0 = _mm256_add_ps(sum0, sum1);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(sum0), _mm256_extractf128_ps(sum0, 1));
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    float s = _mm_cvtss_f32(s4);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static __attribute__((noinline, target("avx2,fma"))) void dot4_f32_avx2(
    const float* w, const float* x0, const float* x1, const float* x2, const float* x3, int n, float out[4]
) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 wv = _mm256_loadu_ps(w + i);
        s0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + i), s0);
        s1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + i), s1);
        s2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + i), s2);
        s3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + i), s3);
    }
    __m128 p0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    p0 = _mm_hadd_ps(p0, p0); p0 = _mm_hadd_ps(p0, p0);
    __m128 p1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
    p1 = _mm_hadd_ps(p1, p1); p1 = _mm_hadd_ps(p1, p1);
    __m128 p2 = _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
    p2 = _mm_hadd_ps(p2, p2); p2 = _mm_hadd_ps(p2, p2);
    __m128 p3 = _mm_add_ps(_mm256_castps256_ps128(s3), _mm256_extractf128_ps(s3, 1));
    p3 = _mm_hadd_ps(p3, p3); p3 = _mm_hadd_ps(p3, p3);
    out[0] = _mm_cvtss_f32(p0);
    out[1] = _mm_cvtss_f32(p1);
    out[2] = _mm_cvtss_f32(p2);
    out[3] = _mm_cvtss_f32(p3);
    for (; i < n; ++i) {
        float wv = w[i];
        out[0] += wv * x0[i];
        out[1] += wv * x1[i];
        out[2] += wv * x2[i];
        out[3] += wv * x3[i];
    }
}

inline const char* cpu_simd_name() {
    return cpu_has_avx2_fma() ? "AVX2+FMA" : "scalar";
}

inline float dot_f32(const float* a, const float* b, int n) {
    return cpu_has_avx2_fma() ? dot_f32_avx2(a, b, n) : dot_f32_scalar(a, b, n);
}

inline void dot4_f32(const float* w, const float* x0, const float* x1, const float* x2, const float* x3, int n, float out[4]) {
    if (cpu_has_avx2_fma()) dot4_f32_avx2(w, x0, x1, x2, x3, n, out);
    else dot4_f32_scalar(w, x0, x1, x2, x3, n, out);
}
#elif defined(N2_CPU_STATIC_AVX2)
inline bool cpu_has_avx2_fma() { return true; }
inline const char* cpu_simd_name() { return "AVX2+FMA"; }

inline float dot_f32(const float* a, const float* b, int n) {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), sum1);
    }
    for (; i + 7 < n; i += 8) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
    }
    sum0 = _mm256_add_ps(sum0, sum1);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(sum0), _mm256_extractf128_ps(sum0, 1));
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    float s = _mm_cvtss_f32(s4);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void dot4_f32(const float* w, const float* x0, const float* x1, const float* x2, const float* x3, int n, float out[4]) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 wv = _mm256_loadu_ps(w + i);
        s0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + i), s0);
        s1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + i), s1);
        s2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + i), s2);
        s3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + i), s3);
    }
    __m128 p0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    p0 = _mm_hadd_ps(p0, p0); p0 = _mm_hadd_ps(p0, p0);
    __m128 p1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
    p1 = _mm_hadd_ps(p1, p1); p1 = _mm_hadd_ps(p1, p1);
    __m128 p2 = _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
    p2 = _mm_hadd_ps(p2, p2); p2 = _mm_hadd_ps(p2, p2);
    __m128 p3 = _mm_add_ps(_mm256_castps256_ps128(s3), _mm256_extractf128_ps(s3, 1));
    p3 = _mm_hadd_ps(p3, p3); p3 = _mm_hadd_ps(p3, p3);
    out[0] = _mm_cvtss_f32(p0);
    out[1] = _mm_cvtss_f32(p1);
    out[2] = _mm_cvtss_f32(p2);
    out[3] = _mm_cvtss_f32(p3);
    for (; i < n; ++i) {
        float wv = w[i];
        out[0] += wv * x0[i];
        out[1] += wv * x1[i];
        out[2] += wv * x2[i];
        out[3] += wv * x3[i];
    }
}
#else
inline bool cpu_has_avx2_fma() { return false; }
inline const char* cpu_simd_name() { return "scalar"; }
inline float dot_f32(const float* a, const float* b, int n) { return dot_f32_scalar(a, b, n); }
inline void dot4_f32(const float* w, const float* x0, const float* x1, const float* x2, const float* x3, int n, float out[4]) {
    dot4_f32_scalar(w, x0, x1, x2, x3, n, out);
}
#endif

inline const float* nf3_tbl() {
    static const float t[8] = {
        -2.15194559f, -1.34390926f, -0.75600529f, -0.24509420f,
         0.24509420f,  0.75600529f,  1.34390926f,  2.15194559f
    };
    return t;
}

inline const float* nf4_tbl() {
    static const float t[16] = {
        -2.73258948f, -2.06901717f, -1.61804640f, -1.25623119f,
        -0.94234049f, -0.65675908f, -0.38804829f, -0.12839501f,
         0.12839501f,  0.38804829f,  0.65675908f,  0.94234049f,
         1.25623119f,  1.61804640f,  2.06901717f,  2.73258948f
    };
    return t;
}

inline const float* nf4_pair_tbl() {
    static const std::vector<float> p = []() {
        const float* c = nf4_tbl();
        std::vector<float> v(256 * 2);
        for (int b = 0; b < 256; ++b) {
            v[b * 2 + 0] = c[b & 0x0Fu];
            v[b * 2 + 1] = c[b >> 4];
        }
        return v;
    }();
    return p.data();
}

inline int32_t dot_i8_scalar(const int8_t* w, const int8_t* x, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    return s;
}

inline void dot4_i8_scalar(const int8_t* w, const int8_t* x0, const int8_t* x1, const int8_t* x2, const int8_t* x3, int n, int32_t out[4]) {
    out[0] = dot_i8_scalar(w, x0, n);
    out[1] = dot_i8_scalar(w, x1, n);
    out[2] = dot_i8_scalar(w, x2, n);
    out[3] = dot_i8_scalar(w, x3, n);
}

inline float vec_dot_nf4_scalar(const uint8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize) {
    const float* pt = nf4_pair_tbl();
    const int half_g = gsize / 2;
    float sum = 0.0f;
    for (int g = 0; g < cols / gsize; ++g) {
        float sc = fermion::fp16_to_fp32(sc_row[g]);
        const uint8_t* qp = q_row + g * half_g;
        const float* xp = x + g * gsize;
        float gsum = 0.0f;
        for (int b = 0; b < half_g; ++b) {
            const float* pr = pt + qp[b] * 2;
            gsum += pr[0] * xp[2 * b] + pr[1] * xp[2 * b + 1];
        }
        sum += gsum * sc;
    }
    return sum;
}

inline float vec_dot_nf3_scalar(const uint8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize) {
    const float* t = nf3_tbl();
    float sum = 0.0f;
    for (int g = 0; g < cols / gsize; ++g) {
        float sc = fermion::fp16_to_fp32(sc_row[g]);
        float gsum = 0.0f;
        int base = g * gsize;
        for (int i = 0; i < gsize; i += 8) {
            const uint8_t* qp = q_row + ((base + i) * 3) / 8;
            uint32_t v = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 8) | (static_cast<uint32_t>(qp[2]) << 16);
            const float* xp = x + base + i;
            gsum += t[v & 7u] * xp[0] + t[(v >> 3) & 7u] * xp[1] + t[(v >> 6) & 7u] * xp[2] + t[(v >> 9) & 7u] * xp[3]
                  + t[(v >> 12) & 7u] * xp[4] + t[(v >> 15) & 7u] * xp[5] + t[(v >> 18) & 7u] * xp[6] + t[(v >> 21) & 7u] * xp[7];
        }
        sum += gsum * sc;
    }
    return sum;
}

inline float vec_dot_q8_g64_scalar(const int8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize) {
    return fermion::vec_dot_q8_g64_row(q_row, sc_row, x, cols, gsize);
}

inline void sylvester_hadamard_scalar(float* x, int n, int block_size) {
    fermion::sylvester_hadamard_vec(x, n, block_size);
}

inline float quantize_row_i8(const float* x, int n, int8_t* out_q8) {
    float ma = 0.0f;
    for (int i = 0; i < n; ++i) ma = std::max(ma, std::fabs(x[i]));
    if (ma < 1e-12f) {
        std::memset(out_q8, 0, static_cast<size_t>(n));
        return 1.0f;
    }
    float sc = ma * (1.0f / 127.0f);
    float inv = 127.0f / ma;
    for (int i = 0; i < n; ++i) {
        int q = static_cast<int>(std::nearbyintf(x[i] * inv));
        out_q8[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
    return sc;
}

#if defined(N2_CPU_X86_RUNTIME_SIMD)
static __attribute__((noinline, target("avx2,fma"))) int32_t dot_i8_avx2(const int8_t* w, const int8_t* x, int n) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        __m256i ax = _mm256_abs_epi8(xv);
        __m256i sw = _mm256_sign_epi8(wv, xv);
        __m256i p16 = _mm256_maddubs_epi16(ax, sw);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
    }
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    int32_t s = _mm_cvtsi128_si32(s4);
    for (; i < n; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    return s;
}

static __attribute__((noinline, target("avx2,fma"))) void dot4_i8_avx2(
    const int8_t* w, const int8_t* x0, const int8_t* x1, const int8_t* x2, const int8_t* x3, int n, int32_t out[4]
) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + i));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + i));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + i));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + i));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(v0), _mm256_sign_epi8(wv, v0)), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(v1), _mm256_sign_epi8(wv, v1)), ones));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(v2), _mm256_sign_epi8(wv, v2)), ones));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(v3), _mm256_sign_epi8(wv, v3)), ones));
    }
    __m128i p0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    p0 = _mm_add_epi32(p0, _mm_shuffle_epi32(p0, _MM_SHUFFLE(1, 0, 3, 2)));
    p0 = _mm_add_epi32(p0, _mm_shuffle_epi32(p0, _MM_SHUFFLE(2, 3, 0, 1)));
    __m128i p1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    p1 = _mm_add_epi32(p1, _mm_shuffle_epi32(p1, _MM_SHUFFLE(1, 0, 3, 2)));
    p1 = _mm_add_epi32(p1, _mm_shuffle_epi32(p1, _MM_SHUFFLE(2, 3, 0, 1)));
    __m128i p2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    p2 = _mm_add_epi32(p2, _mm_shuffle_epi32(p2, _MM_SHUFFLE(1, 0, 3, 2)));
    p2 = _mm_add_epi32(p2, _mm_shuffle_epi32(p2, _MM_SHUFFLE(2, 3, 0, 1)));
    __m128i p3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1));
    p3 = _mm_add_epi32(p3, _mm_shuffle_epi32(p3, _MM_SHUFFLE(1, 0, 3, 2)));
    p3 = _mm_add_epi32(p3, _mm_shuffle_epi32(p3, _MM_SHUFFLE(2, 3, 0, 1)));
    out[0] = _mm_cvtsi128_si32(p0); out[1] = _mm_cvtsi128_si32(p1);
    out[2] = _mm_cvtsi128_si32(p2); out[3] = _mm_cvtsi128_si32(p3);
    for (; i < n; ++i) {
        int32_t wv = static_cast<int32_t>(w[i]);
        out[0] += wv * static_cast<int32_t>(x0[i]);
        out[1] += wv * static_cast<int32_t>(x1[i]);
        out[2] += wv * static_cast<int32_t>(x2[i]);
        out[3] += wv * static_cast<int32_t>(x3[i]);
    }
}

static __attribute__((noinline, target("avx2,fma"))) float vec_dot_nf4_avx2(
    const uint8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize
) {
    const float* pt = nf4_pair_tbl();
    const int half_g = gsize / 2;
    float sum = 0.0f;
    for (int g = 0; g < cols / gsize; ++g) {
        float sc = fermion::fp16_to_fp32(sc_row[g]);
        const uint8_t* qp = q_row + g * half_g;
        const float* xp = x + g * gsize;
        __m256 acc = _mm256_setzero_ps();
        int b = 0;
        for (; b + 3 < half_g; b += 4) {
            const float* p0 = pt + qp[b + 0] * 2;
            const float* p1 = pt + qp[b + 1] * 2;
            const float* p2 = pt + qp[b + 2] * 2;
            const float* p3 = pt + qp[b + 3] * 2;
            __m256 wv = _mm256_setr_ps(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]);
            acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xp + 2 * b), acc);
        }
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        float gsum = _mm_cvtss_f32(s4);
        for (; b < half_g; ++b) {
            const float* pr = pt + qp[b] * 2;
            gsum += pr[0] * xp[2 * b] + pr[1] * xp[2 * b + 1];
        }
        sum += gsum * sc;
    }
    return sum;
}

static __attribute__((noinline, target("avx2,fma"))) float vec_dot_nf3_avx2(
    const uint8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize
) {
    const float* t = nf3_tbl();
    float sum = 0.0f;
    for (int g = 0; g < cols / gsize; ++g) {
        float sc = fermion::fp16_to_fp32(sc_row[g]);
        int base = g * gsize;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < gsize; i += 8) {
            const uint8_t* qp = q_row + ((base + i) * 3) / 8;
            uint32_t v = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 8) | (static_cast<uint32_t>(qp[2]) << 16);
            __m256 wv = _mm256_setr_ps(
                t[v & 7u], t[(v >> 3) & 7u], t[(v >> 6) & 7u], t[(v >> 9) & 7u],
                t[(v >> 12) & 7u], t[(v >> 15) & 7u], t[(v >> 18) & 7u], t[(v >> 21) & 7u]);
            acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + base + i), acc);
        }
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        sum += _mm_cvtss_f32(s4) * sc;
    }
    return sum;
}

static __attribute__((noinline, target("avx2,fma"))) float vec_dot_q8_g64_avx2(
    const int8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize
) {
    const uint8_t* u_row = reinterpret_cast<const uint8_t*>(q_row);
    const __m256i c127 = _mm256_set1_epi32(127);
    float sum = 0.0f;
    for (int g = 0; g < cols / gsize; ++g) {
        float sc = fermion::fp16_to_fp32(sc_row[g]);
        int base = g * gsize;
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < gsize; i += 8) {
            __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(u_row + base + i));
            __m256i i32 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(b8), c127);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_loadu_ps(x + base + i), acc);
        }
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        float gsum = _mm_cvtss_f32(s4);
        for (; i < gsize; ++i) gsum += static_cast<float>(static_cast<int>(u_row[base + i]) - 127) * x[base + i];
        sum += gsum * sc;
    }
    return sum;
}

static __attribute__((noinline, target("avx2,fma"))) void sylvester_hadamard_avx2(float* x, int n, int block_size) {
    const float inv_sqrt_b = 1.0f / std::sqrt(static_cast<float>(block_size));
    const __m256 vscale = _mm256_set1_ps(inv_sqrt_b);
    for (int base = 0; base < n; base += block_size) {
        float* xb = x + base;
        for (int len = 1; len < block_size && len < 8; len <<= 1) {
            for (int i = 0; i < block_size; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float u = xb[i + j];
                    float v = xb[i + j + len];
                    xb[i + j] = u + v;
                    xb[i + j + len] = u - v;
                }
            }
        }
        for (int len = 8; len < block_size; len <<= 1) {
            for (int i = 0; i < block_size; i += (len << 1)) {
                for (int j = 0; j < len; j += 8) {
                    __m256 u = _mm256_loadu_ps(xb + i + j);
                    __m256 v = _mm256_loadu_ps(xb + i + j + len);
                    _mm256_storeu_ps(xb + i + j, _mm256_add_ps(u, v));
                    _mm256_storeu_ps(xb + i + j + len, _mm256_sub_ps(u, v));
                }
            }
        }
        int i = 0;
        for (; i + 7 < block_size; i += 8) {
            _mm256_storeu_ps(xb + i, _mm256_mul_ps(_mm256_loadu_ps(xb + i), vscale));
        }
        for (; i < block_size; ++i) xb[i] *= inv_sqrt_b;
    }
}

inline int32_t dot_i8(const int8_t* w, const int8_t* x, int n) {
    return cpu_has_avx2_fma() ? dot_i8_avx2(w, x, n) : dot_i8_scalar(w, x, n);
}
inline void dot4_i8(const int8_t* w, const int8_t* x0, const int8_t* x1, const int8_t* x2, const int8_t* x3, int n, int32_t out[4]) {
    if (cpu_has_avx2_fma()) dot4_i8_avx2(w, x0, x1, x2, x3, n, out);
    else dot4_i8_scalar(w, x0, x1, x2, x3, n, out);
}
inline float vec_dot_nf4(const uint8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize) {
    return cpu_has_avx2_fma() ? vec_dot_nf4_avx2(q_row, sc_row, x, cols, gsize) : vec_dot_nf4_scalar(q_row, sc_row, x, cols, gsize);
}
inline float vec_dot_nf3(const uint8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize) {
    return cpu_has_avx2_fma() ? vec_dot_nf3_avx2(q_row, sc_row, x, cols, gsize) : vec_dot_nf3_scalar(q_row, sc_row, x, cols, gsize);
}
inline float vec_dot_q8_g64(const int8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize) {
    return cpu_has_avx2_fma() ? vec_dot_q8_g64_avx2(q_row, sc_row, x, cols, gsize) : vec_dot_q8_g64_scalar(q_row, sc_row, x, cols, gsize);
}
inline void sylvester_hadamard_fast(float* x, int n, int block_size) {
    if (cpu_has_avx2_fma()) sylvester_hadamard_avx2(x, n, block_size);
    else sylvester_hadamard_scalar(x, n, block_size);
}
#else
inline int32_t dot_i8(const int8_t* w, const int8_t* x, int n) { return dot_i8_scalar(w, x, n); }
inline void dot4_i8(const int8_t* w, const int8_t* x0, const int8_t* x1, const int8_t* x2, const int8_t* x3, int n, int32_t out[4]) { dot4_i8_scalar(w, x0, x1, x2, x3, n, out); }
inline float vec_dot_nf4(const uint8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize) { return vec_dot_nf4_scalar(q_row, sc_row, x, cols, gsize); }
inline float vec_dot_nf3(const uint8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize) { return vec_dot_nf3_scalar(q_row, sc_row, x, cols, gsize); }
inline float vec_dot_q8_g64(const int8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize) { return vec_dot_q8_g64_scalar(q_row, sc_row, x, cols, gsize); }
inline void sylvester_hadamard_fast(float* x, int n, int block_size) { sylvester_hadamard_scalar(x, n, block_size); }
#endif

struct CpuCodebooks {
    std::vector<uint32_t> exp_cb_u32;   // 65536 entries (256 KB, fits in L2)
    std::vector<uint32_t> vocab_cb_u32; // 65536 entries (256 KB, fits in L2)

    static void build_u32(const int8_t* lut_i8_1024x4, std::vector<uint32_t>& out_u32) {
        out_u32.resize(65536);
        for (int s = 0; s < 65536; ++s) {
            uint16_t m = fermion::mix16_bijective(static_cast<uint16_t>(s));
            int idx = m & 1023;
            int shift = (m >> 14) & 3;
            int signs = (m >> 10) & 15;
            uint32_t packed = 0;
            for (int c = 0; c < 4; ++c) {
                int v = static_cast<int>(lut_i8_1024x4[idx * 4 + ((c + shift) & 3)]);
                if (signs & (1 << c)) v = -v;
                v = std::max(-127, std::min(127, v));
                packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v))) << (c * 8));
            }
            out_u32[s] = packed;
        }
    }

    void init(const fermion::WeightsFile& wf) {
        if (const auto* e = wf.find("lut", "exp_lut_i8")) build_u32(reinterpret_cast<const int8_t*>(wf.ptr(e)), exp_cb_u32);
        if (const auto* v = wf.find("lut", "vocab_lut_i8")) build_u32(reinterpret_cast<const int8_t*>(wf.ptr(v)), vocab_cb_u32);
    }
};

inline void unpack_trellis_i8_row(const uint8_t* rp, int r, int n_tiles, const uint32_t* cb_u32, int8_t* out_i8) {
    uint16_t st[144];
    for (int ti = 0; ti < n_tiles; ++ti) {
        fermion::unpack_trellis_tb(rp + static_cast<size_t>(ti) * 18 * r, r, 144, 16, st);
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_i8 + static_cast<size_t>(ti) * 576);
        for (int t = 0; t < 144; ++t) dst[t] = cb_u32[st[t]];
    }
}

struct CpuR3Entry {
    std::vector<float> signs;
    std::vector<float> Q;
    int cols = 0;
    int bs = 0;
};

struct CpuR3Cache {
    CpuR3Entry embed, head;
    CpuR3Entry attn_in[N_LAYERS], o_in[N_LAYERS], gu[N_LAYERS], dn[N_LAYERS];

    static void fill(CpuR3Entry& e, int li, const char* name, int cols, int bs) {
        e.cols = cols; e.bs = bs;
        fermion::r3_signs(li, name, cols, e.signs);
        int k = cols / bs;
        if (k > 1) fermion::rot_ortho_q(li, name, k, e.Q);
    }

    void init() {
        fill(embed, 0, "v51_embed", HIDDEN, 256);
        fill(head, 0, "v51_head", HIDDEN, 256);
        for (int li = 0; li < N_LAYERS; ++li) {
            fill(attn_in[li], li, "attn_in", HIDDEN, 256);
            fill(o_in[li], li, "o_in", Q_DIM, 1024);
            fill(gu[li], li, "gu", HIDDEN, 256);
            fill(dn[li], li, "dn", INTER_DIM, 128);
        }
    }

    static void apply(float* x, const CpuR3Entry& e, bool inv) {
        const int cols = e.cols, bs = e.bs, k = cols / bs;
        float tmp_buf[Q_DIM];
        if (!inv) {
            for (int i = 0; i < cols; ++i) x[i] *= e.signs[i];
            sylvester_hadamard_fast(x, cols, bs);
            if (k > 1) {
                std::memset(tmp_buf, 0, static_cast<size_t>(cols) * sizeof(float));
                for (int r = 0; r < k; ++r) {
                    for (int m = 0; m < k; ++m) {
                        float qrm = e.Q[r * k + m];
                        const float* xm = x + m * bs;
                        float* tr = tmp_buf + r * bs;
                        for (int j = 0; j < bs; ++j) tr[j] += qrm * xm[j];
                    }
                }
                std::memcpy(x, tmp_buf, static_cast<size_t>(cols) * sizeof(float));
            }
        } else {
            if (k > 1) {
                std::memset(tmp_buf, 0, static_cast<size_t>(cols) * sizeof(float));
                for (int r = 0; r < k; ++r) {
                    for (int m = 0; m < k; ++m) {
                        float qmr = e.Q[m * k + r];
                        const float* xm = x + m * bs;
                        float* tr = tmp_buf + r * bs;
                        for (int j = 0; j < bs; ++j) tr[j] += qmr * xm[j];
                    }
                }
                std::memcpy(x, tmp_buf, static_cast<size_t>(cols) * sizeof(float));
            }
            sylvester_hadamard_fast(x, cols, bs);
            for (int i = 0; i < cols; ++i) x[i] *= e.signs[i];
        }
    }
};

struct ExpertCache {
    static constexpr size_t GU_BYTES = static_cast<size_t>(HIDDEN) * HIDDEN;
    static constexpr size_t DN_BYTES = static_cast<size_t>(HIDDEN) * INTER_DIM;
    static constexpr size_t BYTES_PER_EXPERT = GU_BYTES + DN_BYTES;

    struct Slot {
        int key = -1;
        uint64_t last_used = 0;
        std::vector<int8_t> gu;
        std::vector<int8_t> dn;
    };

    size_t max_slots = 0;
    size_t used_slots = 0;
    int slot_of[N_LAYERS * N_EXPERTS];
    std::vector<Slot> slots;
    uint64_t tick = 0;
    uint64_t hits = 0, misses = 0;

    void init(int cache_mb) {
        std::fill(slot_of, slot_of + N_LAYERS * N_EXPERTS, -1);
        max_slots = (cache_mb <= 0) ? 0 : (static_cast<size_t>(cache_mb) * 1048576ULL) / BYTES_PER_EXPERT;
        used_slots = 0;
        slots.assign(max_slots, Slot{});
        tick = 0; hits = 0; misses = 0;
    }

    int find_hit(int li, int e) {
        if (max_slots == 0) return -1;
        int key = li * N_EXPERTS + e;
        int s = slot_of[key];
        if (s >= 0) {
            slots[s].last_used = ++tick;
            ++hits;
            return s;
        }
        ++misses;
        return -1;
    }

    int alloc_slot(int li, int e) {
        int key = li * N_EXPERTS + e;
        int s = 0;
        if (used_slots < max_slots) {
            s = static_cast<int>(used_slots++);
        } else {
            uint64_t min_t = slots[0].last_used;
            for (size_t i = 1; i < max_slots; ++i) {
                if (slots[i].last_used < min_t) { min_t = slots[i].last_used; s = static_cast<int>(i); }
            }
            if (slots[s].key >= 0) slot_of[slots[s].key] = -1;
        }
        slots[s].key = key;
        slots[s].last_used = ++tick;
        if (slots[s].gu.size() != GU_BYTES) slots[s].gu.resize(GU_BYTES);
        if (slots[s].dn.size() != DN_BYTES) slots[s].dn.resize(DN_BYTES);
        slot_of[key] = s;
        return s;
    }
};

struct CpuHeadAccel {
    std::vector<float> row_norm;
    bool norms_ready = false;
    void reset() { norms_ready = false; row_norm.clear(); }
};

inline float vocab_dot_fast(
    const fermion::WeightsFile& wf, const uint32_t* vocab_cb_u32, int tid,
    const float* h_rot, const int8_t* h_rot_q8, float h_rot_sc, const float* h_final
) {
    const auto& v = wf.head_idx;
    const int C = v.meta.cols;
    if (tid >= v.meta.vb_start) {
        int r = tid - v.meta.vb_start;
        const uint16_t* bf = reinterpret_cast<const uint16_t*>(v.base + v.off_vb) + static_cast<size_t>(r) * C;
        float acc = 0.0f;
        for (int i = 0; i < C; ++i) acc += fermion::bf16_to_fp32(bf[i]) * h_final[i];
        return acc;
    }
    uint8_t tier = (v.base[tid >> 2] >> ((tid & 3) * 2)) & 3;
    uint32_t rk = v.rank_in_tier[tid];
    if (tier == 0) {
        uint64_t row_q_bytes = C / 2;
        uint64_t row_sc_bytes = (C / v.meta.q4_g) * 2;
        const uint8_t* q_ptr = v.base + v.off_q4 + static_cast<uint64_t>(rk) * row_q_bytes;
        const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(v.base + v.off_q4 + static_cast<uint64_t>(v.meta.n_q4) * row_q_bytes + static_cast<uint64_t>(rk) * row_sc_bytes);
        return vec_dot_nf4(q_ptr, sc_ptr, h_rot, C, v.meta.q4_g);
    } else if (tier == 1) {
        uint64_t row_q_bytes = (C * 3) / 8;
        uint64_t row_sc_bytes = (C / v.meta.q3_g) * 2;
        const uint8_t* q_ptr = v.base + v.off_q3 + static_cast<uint64_t>(rk) * row_q_bytes;
        const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(v.base + v.off_q3 + static_cast<uint64_t>(v.meta.n_q3) * row_q_bytes + static_cast<uint64_t>(rk) * row_sc_bytes);
        return vec_dot_nf3(q_ptr, sc_ptr, h_rot, C, v.meta.q3_g);
    } else {
        int n_tiles = C / 576;
        uint64_t row_p_bytes = static_cast<uint64_t>(n_tiles) * 18 * v.meta.tail_r;
        const uint8_t* p_ptr = v.base + v.off_tail + static_cast<uint64_t>(rk) * row_p_bytes;
        const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(v.base + v.off_tail + static_cast<uint64_t>(v.meta.n_tail) * row_p_bytes) + rk;
        float alpha = fermion::fp16_to_fp32(*a_ptr);
        int8_t w_i8[HIDDEN];
        unpack_trellis_i8_row(p_ptr, v.meta.tail_r, n_tiles, vocab_cb_u32, w_i8);
        return static_cast<float>(dot_i8(w_i8, h_rot_q8, C)) * (alpha * h_rot_sc * (1.0f / 36.0f));
    }
}

inline void rmsnorm_f32(const float* x, int n, float* out) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + RMS_EPS);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv;
}

inline void rmsnorm_bf16(const float* x, const uint16_t* w_bf16, int n, float* out, bool no_gamma = false) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + RMS_EPS);
    if (no_gamma || !w_bf16) {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv;
    } else {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * fermion::bf16_to_fp32(w_bf16[i]);
    }
}

inline void l2_clip(float* x, int n, float thresh) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    float norm = std::sqrt(static_cast<float>(ss) + 1e-12f);
    float sc = std::min(1.0f, thresh / (norm + 1e-6f));
    if (sc < 1.0f) {
        for (int i = 0; i < n; ++i) x[i] *= sc;
    }
}

// Causal depthwise conv1d (width=4) ring buffer update: (conv(x) + x) / sqrt(5)
inline void step_conv1d_f32(float* ring4, const float* w_f32, int dim, float* x) {
    constexpr float INV_SQRT5 = 0.4472135954999579f;
    for (int d = 0; d < dim; ++d) {
        float* r = ring4 + d * 4;
        r[0] = r[1]; r[1] = r[2]; r[2] = r[3]; r[3] = x[d];
        const float* w = w_f32 + d * 4;
        float conv = r[0] * w[0] + r[1] * w[1] + r[2] * w[2] + r[3] * w[3];
        x[d] = (conv + x[d]) * INV_SQRT5;
    }
}

// Dynamic causal depthwise conv1d (width=4) for global layers: (conv(x) + x) / 3.0
inline void step_dynamic_conv1d_f32(
    float* ring4,
    const uint16_t* stat_w_bf16, // [4, KV_DIM]
    const uint16_t* wp_bf16,     // [32, HIDDEN]
    const float* h_in,           // [HIDDEN]
    float* x                     // [KV_DIM]
) {
    float dyn_w[32]; // [8 kv_heads, 4 taps]
    for (int r = 0; r < 32; ++r) {
        const uint16_t* wr = wp_bf16 + r * HIDDEN;
        double acc = 0.0;
        for (int c = 0; c < HIDDEN; ++c) acc += fermion::bf16_to_fp32(wr[c]) * h_in[c];
        dyn_w[r] = static_cast<float>(acc);
    }
    for (int d = 0; d < KV_DIM; ++d) {
        int kv_h = d / HEAD_DIM;
        float* r = ring4 + d * 4;
        r[3] = r[2]; r[2] = r[1]; r[1] = r[0]; r[0] = x[d];
        float conv = 0.0f;
        for (int tap = 0; tap < 4; ++tap) {
            float w = fermion::bf16_to_fp32(stat_w_bf16[tap * KV_DIM + d]) + dyn_w[kv_h * 4 + tap];
            conv += r[tap] * w;
        }
        x[d] = (conv + x[d]) / 3.0f;
    }
}

inline void block_attn_res_batch(
    const std::vector<std::vector<float>>& blocks,
    const float* cur_BxH,
    int B,
    const float* query_f32,
    float* out_BxH
) {
    if (!query_f32) {
        std::memcpy(out_BxH, cur_BxH, static_cast<size_t>(B) * HIDDEN * sizeof(float));
        return;
    }
    const size_t nb = blocks.size();
    const size_t n_tot = nb + 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HIDDEN));
    #pragma omp parallel for schedule(static) if(B >= 4)
    for (int t = 0; t < B; ++t) {
        std::vector<float> normed(n_tot * HIDDEN);
        std::vector<float> logits(n_tot);
        float max_l = -1e30f;
        for (size_t i = 0; i < n_tot; ++i) {
            const float* src = (i < nb) ? (blocks[i].data() + static_cast<size_t>(t) * HIDDEN) : (cur_BxH + static_cast<size_t>(t) * HIDDEN);
            float* dst = normed.data() + i * HIDDEN;
            rmsnorm_f32(src, HIDDEN, dst);
            double dot = 0.0;
            for (int c = 0; c < HIDDEN; ++c) dot += static_cast<double>(dst[c]) * query_f32[c];
            logits[i] = static_cast<float>(dot) * scale;
            if (logits[i] > max_l) max_l = logits[i];
        }
        float sum_e = 0.0f;
        for (size_t i = 0; i < n_tot; ++i) {
            logits[i] = std::exp(logits[i] - max_l);
            sum_e += logits[i];
        }
        float* ot = out_BxH + static_cast<size_t>(t) * HIDDEN;
        std::fill(ot, ot + HIDDEN, 0.0f);
        for (size_t i = 0; i < n_tot; ++i) {
            float w = logits[i] / sum_e;
            const float* nr = normed.data() + i * HIDDEN;
            for (int c = 0; c < HIDDEN; ++c) ot[c] += w * nr[c];
        }
    }
}

inline void matvec_nf_batch(const fermion::WeightsFile& wf, const std::string& prefix, const float* X, int B, int rows, int cols, float* out) {
    const auto* te_q = wf.find(prefix, "q");
    const auto* te_sc = wf.find(prefix, "sc");
    if (!te_q || !te_sc) {
        std::fill(out, out + static_cast<size_t>(B) * rows, 0.0f);
        return;
    }
    int bits = 4;
    int gsize = te_q->gsize > 0 ? te_q->gsize : 128;
    if (te_q->nbytes == static_cast<uint64_t>(rows) * cols * 3 / 8) bits = 3;
    else if (te_q->nbytes == static_cast<uint64_t>(rows) * cols * 5 / 8) bits = 5;
    const uint8_t* q_ptr = wf.ptr(te_q);
    const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(wf.ptr(te_sc));
    const size_t row_q_bytes = static_cast<size_t>(cols) * bits / 8;
    const size_t row_sc_elems = static_cast<size_t>(cols) / gsize;

    if (B == 1) {
        if (bits == 4) {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < rows; ++r) {
                out[r] = vec_dot_nf4(q_ptr + r * row_q_bytes, sc_ptr + r * row_sc_elems, X, cols, gsize);
            }
        } else if (bits == 3) {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < rows; ++r) {
                out[r] = vec_dot_nf3(q_ptr + r * row_q_bytes, sc_ptr + r * row_sc_elems, X, cols, gsize);
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < rows; ++r) {
                out[r] = fermion::vec_dot_nf_row(q_ptr + r * row_q_bytes, sc_ptr + r * row_sc_elems, X, cols, bits, gsize);
            }
        }
        return;
    }
    #pragma omp parallel
    {
        std::vector<float> w_row(cols);
        #pragma omp for schedule(static) nowait
        for (int r = 0; r < rows; ++r) {
            fermion::dequant_nf_row(q_ptr + r * row_q_bytes, sc_ptr + r * row_sc_elems, cols, bits, gsize, w_row.data());
            int t = 0;
            for (; t + 3 < B; t += 4) {
                float d4[4];
                dot4_f32(w_row.data(),
                    X + static_cast<size_t>(t + 0) * cols,
                    X + static_cast<size_t>(t + 1) * cols,
                    X + static_cast<size_t>(t + 2) * cols,
                    X + static_cast<size_t>(t + 3) * cols,
                    cols, d4);
                out[static_cast<size_t>(t + 0) * rows + r] = d4[0];
                out[static_cast<size_t>(t + 1) * rows + r] = d4[1];
                out[static_cast<size_t>(t + 2) * rows + r] = d4[2];
                out[static_cast<size_t>(t + 3) * rows + r] = d4[3];
            }
            for (; t < B; ++t) {
                out[static_cast<size_t>(t) * rows + r] = dot_f32(w_row.data(), X + static_cast<size_t>(t) * cols, cols);
            }
        }
    }
}

inline void matvec_q8_g64_batch(const fermion::WeightsFile& wf, const std::string& k0, const std::string& k1, int rows, int cols, const float* X, int B, float* out) {
    const auto* te = wf.find(k0, k1);
    if (!te) {
        std::fill(out, out + static_cast<size_t>(B) * rows, 0.0f);
        return;
    }
    const int gsize = 64;
    const int8_t* q_ptr = reinterpret_cast<const int8_t*>(wf.ptr(te));
    const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(wf.ptr(te) + static_cast<size_t>(rows) * cols);
    const size_t sc_per_row = cols / gsize;
    if (B == 1) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            out[r] = vec_dot_q8_g64(q_ptr + static_cast<size_t>(r) * cols, sc_ptr + static_cast<size_t>(r) * sc_per_row, X, cols, gsize);
        }
        return;
    }
    #pragma omp parallel
    {
        std::vector<float> w_row(cols);
        #pragma omp for schedule(static) nowait
        for (int r = 0; r < rows; ++r) {
            fermion::dequant_q8_g64(q_ptr + static_cast<size_t>(r) * cols, sc_ptr + static_cast<size_t>(r) * sc_per_row, cols, gsize, w_row.data());
            int t = 0;
            for (; t + 3 < B; t += 4) {
                float d4[4];
                dot4_f32(w_row.data(),
                    X + static_cast<size_t>(t + 0) * cols,
                    X + static_cast<size_t>(t + 1) * cols,
                    X + static_cast<size_t>(t + 2) * cols,
                    X + static_cast<size_t>(t + 3) * cols,
                    cols, d4);
                out[static_cast<size_t>(t + 0) * rows + r] = d4[0];
                out[static_cast<size_t>(t + 1) * rows + r] = d4[1];
                out[static_cast<size_t>(t + 2) * rows + r] = d4[2];
                out[static_cast<size_t>(t + 3) * rows + r] = d4[3];
            }
            for (; t < B; ++t) {
                out[static_cast<size_t>(t) * rows + r] = dot_f32(w_row.data(), X + static_cast<size_t>(t) * cols, cols);
            }
        }
    }
}

inline void run_message_gate_batch(
    const fermion::WeightsFile& wf,
    const std::string& prefix,
    const float* cur_BxH,
    const float* prev_BxH,
    int B,
    float* out_BxH
) {
    const auto* te_d = wf.find("side", prefix + ".down_proj.weight");
    const auto* te_f = wf.find("side", prefix + ".forget_gate_proj.weight");
    const auto* te_m = wf.find("side", prefix + ".message_gate_proj.weight");
    if (!te_d || !te_f || !te_m) {
        std::memcpy(out_BxH, cur_BxH, static_cast<size_t>(B) * HIDDEN * sizeof(float));
        return;
    }
    std::vector<float> cat(static_cast<size_t>(B) * HIDDEN * 2);
    for (int t = 0; t < B; ++t) {
        rmsnorm_f32(cur_BxH + static_cast<size_t>(t) * HIDDEN, HIDDEN, cat.data() + static_cast<size_t>(t) * HIDDEN * 2);
        rmsnorm_f32(prev_BxH + static_cast<size_t>(t) * HIDDEN, HIDDEN, cat.data() + static_cast<size_t>(t) * HIDDEN * 2 + HIDDEN);
    }
    std::vector<float> z(static_cast<size_t>(B) * 64), fg(static_cast<size_t>(B) * HIDDEN), mg(static_cast<size_t>(B) * HIDDEN);
    matvec_q8_g64_batch(wf, "side", prefix + ".down_proj.weight", 64, 4608, cat.data(), B, z.data());
    matvec_q8_g64_batch(wf, "side", prefix + ".forget_gate_proj.weight", HIDDEN, 64, z.data(), B, fg.data());
    matvec_q8_g64_batch(wf, "side", prefix + ".message_gate_proj.weight", HIDDEN, 64, z.data(), B, mg.data());
    for (size_t i = 0; i < static_cast<size_t>(B) * HIDDEN; ++i) {
        out_BxH[i] = (1.0f - std::tanh(fg[i])) * cur_BxH[i] + std::tanh(mg[i]) * prev_BxH[i];
    }
}

struct MoeLayerIndex {
    const int8_t* gu_rates = nullptr;
    const int8_t* dn_rates = nullptr;
    const uint16_t* gu_alpha = nullptr;
    const uint16_t* dn_alpha = nullptr;
    const uint8_t* gu_pr[9] = {};
    const uint8_t* dn_pr[9] = {};
    int gu_rank[N_EXPERTS] = {};
    int dn_rank[N_EXPERTS] = {};
};

inline void build_moe_index(const fermion::WeightsFile& wf, int li, MoeLayerIndex& m) {
    char lbuf[8];
    std::snprintf(lbuf, sizeof(lbuf), "L%02d", li);
    std::string lstr(lbuf);
    m.gu_rates = reinterpret_cast<const int8_t*>(wf.ptr(wf.find(lstr, "gu::rates")));
    m.dn_rates = reinterpret_cast<const int8_t*>(wf.ptr(wf.find(lstr, "dn::rates")));
    m.gu_alpha = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find(lstr, "gu::alpha")));
    m.dn_alpha = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find(lstr, "dn::alpha")));
    for (int r = 4; r <= 8; ++r) {
        m.gu_pr[r] = wf.ptr(wf.find(lstr, "gu::p_r" + std::to_string(r)));
        m.dn_pr[r] = wf.ptr(wf.find(lstr, "dn::p_r" + std::to_string(r)));
    }
    int gcnt[9] = {}, dcnt[9] = {};
    for (int e = 0; e < N_EXPERTS; ++e) {
        int gr = m.gu_rates ? m.gu_rates[e] : 4;
        int dr = m.dn_rates ? m.dn_rates[e] : 4;
        m.gu_rank[e] = gcnt[gr]++;
        m.dn_rank[e] = dcnt[dr]++;
    }
}

inline void run_moe_batch(
    const fermion::WeightsFile& wf,
    const MoeLayerIndex& m,
    int li,
    const float* h_mlp_BxH,
    const float* gate_logits_BxE,
    const float* ebias,
    int B,
    float* y_moe_BxH,
    const uint32_t* exp_cb_u32 = nullptr,
    ExpertCache* cache = nullptr,
    const CpuR3Cache* r3_cache = nullptr
) {
    struct TokRef { int t; int ki; };
    std::vector<TokRef> buckets[N_EXPERTS];
    std::vector<float> slot_w(static_cast<size_t>(B) * TOP_K);
    std::vector<float> x_moe(h_mlp_BxH, h_mlp_BxH + static_cast<size_t>(B) * HIDDEN);
    std::vector<int8_t> x_moe_q8(static_cast<size_t>(B) * HIDDEN);
    std::vector<float> x_moe_sc(B);
    constexpr float INV_SIGMA = 1.0f / 36.0f;

    for (int t = 0; t < B; ++t) {
        const float* gl = gate_logits_BxE + static_cast<size_t>(t) * N_EXPERTS;
        std::vector<int> exp_ids(N_EXPERTS);
        std::iota(exp_ids.begin(), exp_ids.end(), 0);
        std::partial_sort(exp_ids.begin(), exp_ids.begin() + TOP_K, exp_ids.end(),
            [&](int a, int b) {
                float sa = sigmoid(gl[a]) + (ebias ? ebias[a] : 0.0f);
                float sb = sigmoid(gl[b]) + (ebias ? ebias[b] : 0.0f);
                return sa > sb;
            });
        float wsum = 0.0f, top_w[TOP_K];
        for (int ki = 0; ki < TOP_K; ++ki) {
            top_w[ki] = sigmoid(gl[exp_ids[ki]]);
            wsum += top_w[ki];
        }
        for (int ki = 0; ki < TOP_K; ++ki) {
            slot_w[static_cast<size_t>(t) * TOP_K + ki] = (top_w[ki] / (wsum + 1e-9f)) * ROUTE_SCALE;
            buckets[exp_ids[ki]].push_back({t, ki});
        }
        float* xt = x_moe.data() + static_cast<size_t>(t) * HIDDEN;
        if (r3_cache) CpuR3Cache::apply(xt, r3_cache->gu[li], false);
        else fermion::r3_apply_vec(xt, li, "gu", HIDDEN, false, 256);
        x_moe_sc[t] = quantize_row_i8(xt, HIDDEN, x_moe_q8.data() + static_cast<size_t>(t) * HIDDEN);
    }

    const bool use_i8 = (exp_cb_u32 != nullptr && !false);
    std::vector<float> exp_outs(static_cast<size_t>(B) * TOP_K * HIDDEN, 0.0f);
    for (int e = 0; e < N_EXPERTS; ++e) {
        const int M = static_cast<int>(buckets[e].size());
        if (M == 0) continue;

        int gr = m.gu_rates[e];
        const int n_tiles_gu = HIDDEN / 576;
        const size_t row_bytes_gu = static_cast<size_t>(n_tiles_gu) * 18 * gr;
        const uint8_t* gu_exp_p = m.gu_pr[gr] + static_cast<size_t>(m.gu_rank[e]) * HIDDEN * row_bytes_gu;
        const uint16_t* gu_exp_a = m.gu_alpha + static_cast<size_t>(e) * HIDDEN;

        int dr = m.dn_rates[e];
        const int n_tiles_dn = INTER_DIM / 576;
        const size_t row_bytes_dn = static_cast<size_t>(n_tiles_dn) * 18 * dr;
        const uint8_t* dn_exp_p = m.dn_pr[dr] + static_cast<size_t>(m.dn_rank[e]) * HIDDEN * row_bytes_dn;
        const uint16_t* dn_exp_a = m.dn_alpha + static_cast<size_t>(e) * HIDDEN;

        std::vector<float> hmid(static_cast<size_t>(M) * INTER_DIM);
        int cache_slot = (use_i8 && cache) ? cache->find_hit(li, e) : -1;
        bool fill_cache = false;
        if (use_i8 && cache && cache->max_slots > 0 && cache_slot < 0) {
            cache_slot = cache->alloc_slot(li, e);
            fill_cache = true;
        }

        if (use_i8) {
            int8_t* gu_cache_p = (cache_slot >= 0) ? cache->slots[cache_slot].gu.data() : nullptr;
            #pragma omp parallel
            {
                int8_t wg_loc[HIDDEN], wu_loc[HIDDEN];
                #pragma omp for schedule(static) nowait
                for (int row = 0; row < INTER_DIM; ++row) {
                    const int8_t* wg = nullptr;
                    const int8_t* wu = nullptr;
                    if (gu_cache_p && !fill_cache) {
                        wg = gu_cache_p + static_cast<size_t>(row) * HIDDEN;
                        wu = gu_cache_p + static_cast<size_t>(row + INTER_DIM) * HIDDEN;
                    } else {
                        int8_t* wg_dst = gu_cache_p ? (gu_cache_p + static_cast<size_t>(row) * HIDDEN) : wg_loc;
                        int8_t* wu_dst = gu_cache_p ? (gu_cache_p + static_cast<size_t>(row + INTER_DIM) * HIDDEN) : wu_loc;
                        unpack_trellis_i8_row(gu_exp_p + static_cast<size_t>(row) * row_bytes_gu, gr, n_tiles_gu, exp_cb_u32, wg_dst);
                        unpack_trellis_i8_row(gu_exp_p + static_cast<size_t>(row + INTER_DIM) * row_bytes_gu, gr, n_tiles_gu, exp_cb_u32, wu_dst);
                        wg = wg_dst;
                        wu = wu_dst;
                    }
                    float ag = fermion::fp16_to_fp32(gu_exp_a[row]) * INV_SIGMA;
                    float au = fermion::fp16_to_fp32(gu_exp_a[row + INTER_DIM]) * INV_SIGMA;
                    int mi = 0;
                    for (; mi + 3 < M; mi += 4) {
                        int t0 = buckets[e][mi + 0].t, t1 = buckets[e][mi + 1].t;
                        int t2 = buckets[e][mi + 2].t, t3 = buckets[e][mi + 3].t;
                        int32_t g4[4], u4[4];
                        dot4_i8(wg,
                            x_moe_q8.data() + static_cast<size_t>(t0) * HIDDEN,
                            x_moe_q8.data() + static_cast<size_t>(t1) * HIDDEN,
                            x_moe_q8.data() + static_cast<size_t>(t2) * HIDDEN,
                            x_moe_q8.data() + static_cast<size_t>(t3) * HIDDEN,
                            HIDDEN, g4);
                        dot4_i8(wu,
                            x_moe_q8.data() + static_cast<size_t>(t0) * HIDDEN,
                            x_moe_q8.data() + static_cast<size_t>(t1) * HIDDEN,
                            x_moe_q8.data() + static_cast<size_t>(t2) * HIDDEN,
                            x_moe_q8.data() + static_cast<size_t>(t3) * HIDDEN,
                            HIDDEN, u4);
                        int ts[4] = {t0, t1, t2, t3};
                        for (int k = 0; k < 4; ++k) {
                            float xs = x_moe_sc[ts[k]];
                            float g_raw = static_cast<float>(g4[k]) * (xs * ag);
                            float u_raw = static_cast<float>(u4[k]) * (xs * au);
                            float g_cap = std::tanh(g_raw / MLP_GATE_CAP) * MLP_GATE_CAP;
                            float u_cap = std::tanh(u_raw / MLP_UP_CAP) * MLP_UP_CAP;
                            hmid[static_cast<size_t>(mi + k) * INTER_DIM + row] = (g_cap * sigmoid(g_raw)) * u_cap;
                        }
                    }
                    for (; mi < M; ++mi) {
                        int tm = buckets[e][mi].t;
                        const int8_t* xm = x_moe_q8.data() + static_cast<size_t>(tm) * HIDDEN;
                        float xs = x_moe_sc[tm];
                        float g_raw = static_cast<float>(dot_i8(wg, xm, HIDDEN)) * (xs * ag);
                        float u_raw = static_cast<float>(dot_i8(wu, xm, HIDDEN)) * (xs * au);
                        float g_cap = std::tanh(g_raw / MLP_GATE_CAP) * MLP_GATE_CAP;
                        float u_cap = std::tanh(u_raw / MLP_UP_CAP) * MLP_UP_CAP;
                        hmid[static_cast<size_t>(mi) * INTER_DIM + row] = (g_cap * sigmoid(g_raw)) * u_cap;
                    }
                }
            }
        } else {
            #pragma omp parallel
            {
                std::vector<float> wg(HIDDEN), wu(HIDDEN);
                #pragma omp for schedule(static) nowait
                for (int row = 0; row < INTER_DIM; ++row) {
                    const uint8_t* rp_g = gu_exp_p + static_cast<size_t>(row) * row_bytes_gu;
                    const uint8_t* rp_u = gu_exp_p + static_cast<size_t>(row + INTER_DIM) * row_bytes_gu;
                    float ag = fermion::fp16_to_fp32(gu_exp_a[row]);
                    float au = fermion::fp16_to_fp32(gu_exp_a[row + INTER_DIM]);
                    for (int ti = 0; ti < n_tiles_gu; ++ti) {
                        uint16_t sg[144], su[144];
                        fermion::unpack_trellis_tb(rp_g + ti * 18 * gr, gr, 144, 16, sg);
                        fermion::unpack_trellis_tb(rp_u + ti * 18 * gr, gr, 144, 16, su);
                        for (int t = 0; t < 144; ++t) {
                            const float* cg = wf.exp_cb.data() + sg[t] * 4;
                            const float* cu = wf.exp_cb.data() + su[t] * 4;
                            for (int c = 0; c < 4; ++c) {
                                wg[ti * 576 + t * 4 + c] = cg[c];
                                wu[ti * 576 + t * 4 + c] = cu[c];
                            }
                        }
                    }
                    for (int mi = 0; mi < M; ++mi) {
                        const float* xm = x_moe.data() + static_cast<size_t>(buckets[e][mi].t) * HIDDEN;
                        float g_raw = dot_f32(wg.data(), xm, HIDDEN) * ag;
                        float u_raw = dot_f32(wu.data(), xm, HIDDEN) * au;
                        float g_cap = std::tanh(g_raw / MLP_GATE_CAP) * MLP_GATE_CAP;
                        float u_cap = std::tanh(u_raw / MLP_UP_CAP) * MLP_UP_CAP;
                        hmid[static_cast<size_t>(mi) * INTER_DIM + row] = (g_cap * sigmoid(g_raw)) * u_cap;
                    }
                }
            }
        }

        std::vector<int8_t> hmid_q8(use_i8 ? static_cast<size_t>(M) * INTER_DIM : 0);
        std::vector<float> hmid_sc(use_i8 ? static_cast<size_t>(M) : 0);
        for (int mi = 0; mi < M; ++mi) {
            float* hm = hmid.data() + static_cast<size_t>(mi) * INTER_DIM;
            if (r3_cache) CpuR3Cache::apply(hm, r3_cache->dn[li], false);
            else fermion::r3_apply_vec(hm, li, "dn", INTER_DIM, false, 128);
            if (use_i8) hmid_sc[mi] = quantize_row_i8(hm, INTER_DIM, hmid_q8.data() + static_cast<size_t>(mi) * INTER_DIM);
        }

        if (use_i8) {
            int8_t* dn_cache_p = (cache_slot >= 0) ? cache->slots[cache_slot].dn.data() : nullptr;
            #pragma omp parallel
            {
                int8_t wd_loc[INTER_DIM];
                #pragma omp for schedule(static) nowait
                for (int row = 0; row < HIDDEN; ++row) {
                    const int8_t* wd = nullptr;
                    if (dn_cache_p && !fill_cache) {
                        wd = dn_cache_p + static_cast<size_t>(row) * INTER_DIM;
                    } else {
                        int8_t* wd_dst = dn_cache_p ? (dn_cache_p + static_cast<size_t>(row) * INTER_DIM) : wd_loc;
                        unpack_trellis_i8_row(dn_exp_p + static_cast<size_t>(row) * row_bytes_dn, dr, n_tiles_dn, exp_cb_u32, wd_dst);
                        wd = wd_dst;
                    }
                    float ad = fermion::fp16_to_fp32(dn_exp_a[row]) * INV_SIGMA;
                    int mi = 0;
                    for (; mi + 3 < M; mi += 4) {
                        int32_t d4[4];
                        dot4_i8(wd,
                            hmid_q8.data() + static_cast<size_t>(mi + 0) * INTER_DIM,
                            hmid_q8.data() + static_cast<size_t>(mi + 1) * INTER_DIM,
                            hmid_q8.data() + static_cast<size_t>(mi + 2) * INTER_DIM,
                            hmid_q8.data() + static_cast<size_t>(mi + 3) * INTER_DIM,
                            INTER_DIM, d4);
                        for (int k = 0; k < 4; ++k) {
                            const auto& br = buckets[e][mi + k];
                            exp_outs[(static_cast<size_t>(br.t) * TOP_K + br.ki) * HIDDEN + row] = static_cast<float>(d4[k]) * (hmid_sc[mi + k] * ad);
                        }
                    }
                    for (; mi < M; ++mi) {
                        const auto& br = buckets[e][mi];
                        int32_t dv = dot_i8(wd, hmid_q8.data() + static_cast<size_t>(mi) * INTER_DIM, INTER_DIM);
                        exp_outs[(static_cast<size_t>(br.t) * TOP_K + br.ki) * HIDDEN + row] = static_cast<float>(dv) * (hmid_sc[mi] * ad);
                    }
                }
            }
        } else {
            #pragma omp parallel
            {
                std::vector<float> wd(INTER_DIM);
                #pragma omp for schedule(static) nowait
                for (int row = 0; row < HIDDEN; ++row) {
                    const uint8_t* rp_d = dn_exp_p + static_cast<size_t>(row) * row_bytes_dn;
                    float ad = fermion::fp16_to_fp32(dn_exp_a[row]);
                    for (int ti = 0; ti < n_tiles_dn; ++ti) {
                        uint16_t sd[144];
                        fermion::unpack_trellis_tb(rp_d + ti * 18 * dr, dr, 144, 16, sd);
                        for (int t = 0; t < 144; ++t) {
                            const float* cd = wf.exp_cb.data() + sd[t] * 4;
                            for (int c = 0; c < 4; ++c) wd[ti * 576 + t * 4 + c] = cd[c];
                        }
                    }
                    for (int mi = 0; mi < M; ++mi) {
                        const auto& br = buckets[e][mi];
                        float val = dot_f32(wd.data(), hmid.data() + static_cast<size_t>(mi) * INTER_DIM, INTER_DIM) * ad;
                        exp_outs[(static_cast<size_t>(br.t) * TOP_K + br.ki) * HIDDEN + row] = val;
                    }
                }
            }
        }
    }

    std::fill(y_moe_BxH, y_moe_BxH + static_cast<size_t>(B) * HIDDEN, 0.0f);
    for (int t = 0; t < B; ++t) {
        float* yt = y_moe_BxH + static_cast<size_t>(t) * HIDDEN;
        for (int ki = 0; ki < TOP_K; ++ki) {
            float w = slot_w[static_cast<size_t>(t) * TOP_K + ki];
            const float* src = exp_outs.data() + (static_cast<size_t>(t) * TOP_K + ki) * HIDDEN;
            for (int c = 0; c < HIDDEN; ++c) yt[c] += src[c] * w;
        }
    }
}

inline uint16_t fp32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) ++half_m;
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x400u) {
            half_m = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
}

struct CpuState {
    int max_seq = 128;
    int kv_mode = 0; // 0=fp16, 1=q4 (n2kv4), 2=q8
    size_t pass_tok_off[48] = {};
    std::vector<uint16_t> k_f16, v_f16;
    std::vector<uint8_t> k_q4, v_q4;
    std::vector<int8_t> k_q8, v_q8;
    std::vector<uint16_t> k_sc, v_sc;
    std::vector<float> conv_k, conv_v, conv_pa, conv_pm;

    void init(int mseq, int use_kv_mode = 0) {
        max_seq = mseq;
        kv_mode = use_kv_mode;
        size_t tot_toks = 0;
        for (int p = 0; p < 48; ++p) {
            int cap = is_local_cache_pass(p) ? SLIDING_WINDOW : max_seq;
            pass_tok_off[p] = tot_toks;
            tot_toks += static_cast<size_t>(cap);
        }
        k_f16.clear(); v_f16.clear();
        k_q4.clear(); v_q4.clear();
        k_q8.clear(); v_q8.clear();
        k_sc.clear(); v_sc.clear();
        if (kv_mode == 1) {
            k_q4.assign(tot_toks * (KV_DIM / 2), 0);
            v_q4.assign(tot_toks * (KV_DIM / 2), 0);
            k_sc.assign(tot_toks * N_KV_HEADS * 4, 0);
            v_sc.assign(tot_toks * N_KV_HEADS * 4, 0);
        } else if (kv_mode == 2) {
            k_q8.assign(tot_toks * KV_DIM, 0);
            v_q8.assign(tot_toks * KV_DIM, 0);
            k_sc.assign(tot_toks * N_KV_HEADS * 4, 0);
            v_sc.assign(tot_toks * N_KV_HEADS * 4, 0);
        } else {
            k_f16.assign(tot_toks * KV_DIM, 0);
            v_f16.assign(tot_toks * KV_DIM, 0);
        }
        conv_k.assign(48ull * KV_DIM * 4, 0.0f);
        conv_v.assign(48ull * KV_DIM * 4, 0.0f);
        conv_pa.assign(48ull * HIDDEN * 4, 0.0f);
        conv_pm.assign(48ull * HIDDEN * 4, 0.0f);
    }

    void reset() {
        std::fill(conv_k.begin(), conv_k.end(), 0.0f);
        std::fill(conv_v.begin(), conv_v.end(), 0.0f);
        std::fill(conv_pa.begin(), conv_pa.end(), 0.0f);
        std::fill(conv_pm.begin(), conv_pm.end(), 0.0f);
    }

    size_t head_slot(int pass_idx, int pos, int kv_h) const {
        int slot = is_local_cache_pass(pass_idx) ? (pos & SLIDING_MASK) : pos;
        return (pass_tok_off[pass_idx] + static_cast<size_t>(slot)) * N_KV_HEADS + static_cast<size_t>(kv_h);
    }

    void store_kv(int pass_idx, int pos, const float* kt, const float* vt) {
        for (int kv_h = 0; kv_h < N_KV_HEADS; ++kv_h) {
            size_t hs = head_slot(pass_idx, pos, kv_h);
            const float* kh = kt + kv_h * HEAD_DIM;
            const float* vh = vt + kv_h * HEAD_DIM;
            if (kv_mode == 1) {
                for (int g = 0; g < 4; ++g) {
                    const float* kg = kh + g * 32;
                    const float* vg = vh + g * 32;
                    float km = 0.0f, vm = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        km = std::max(km, std::fabs(kg[i]));
                        vm = std::max(vm, std::fabs(vg[i]));
                    }
                    float sk = std::max(km * 0.14285714285714285f, 1e-8f);
                    float sv = std::max(vm * 0.14285714285714285f, 1e-8f);
                    k_sc[hs * 4 + g] = fp32_to_fp16(sk);
                    v_sc[hs * 4 + g] = fp32_to_fp16(sv);
                    uint8_t* kout = k_q4.data() + hs * 64 + g * 16;
                    uint8_t* vout = v_q4.data() + hs * 64 + g * 16;
                    for (int j = 0; j < 16; ++j) {
                        int qk0 = static_cast<int>(std::nearbyintf(kg[2 * j] / sk));
                        int qk1 = static_cast<int>(std::nearbyintf(kg[2 * j + 1] / sk));
                        int qv0 = static_cast<int>(std::nearbyintf(vg[2 * j] / sv));
                        int qv1 = static_cast<int>(std::nearbyintf(vg[2 * j + 1] / sv));
                        qk0 = std::max(-7, std::min(7, qk0)) + 8;
                        qk1 = std::max(-7, std::min(7, qk1)) + 8;
                        qv0 = std::max(-7, std::min(7, qv0)) + 8;
                        qv1 = std::max(-7, std::min(7, qv1)) + 8;
                        kout[j] = static_cast<uint8_t>(qk0 | (qk1 << 4));
                        vout[j] = static_cast<uint8_t>(qv0 | (qv1 << 4));
                    }
                }
            } else if (kv_mode == 2) {
                for (int g = 0; g < 4; ++g) {
                    const float* kg = kh + g * 32;
                    const float* vg = vh + g * 32;
                    float km = 0.0f, vm = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        km = std::max(km, std::fabs(kg[i]));
                        vm = std::max(vm, std::fabs(vg[i]));
                    }
                    float sk = std::max(km / 127.0f, 1e-8f);
                    float sv = std::max(vm / 127.0f, 1e-8f);
                    k_sc[hs * 4 + g] = fp32_to_fp16(sk);
                    v_sc[hs * 4 + g] = fp32_to_fp16(sv);
                    int8_t* kout = k_q8.data() + hs * HEAD_DIM + g * 32;
                    int8_t* vout = v_q8.data() + hs * HEAD_DIM + g * 32;
                    for (int i = 0; i < 32; ++i) {
                        int qk = static_cast<int>(std::nearbyintf(kg[i] / sk));
                        int qv = static_cast<int>(std::nearbyintf(vg[i] / sv));
                        kout[i] = static_cast<int8_t>(std::max(-127, std::min(127, qk)));
                        vout[i] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
                    }
                }
            } else {
                uint16_t* kout = k_f16.data() + hs * HEAD_DIM;
                uint16_t* vout = v_f16.data() + hs * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    kout[d] = fp32_to_fp16(kh[d]);
                    vout[d] = fp32_to_fp16(vh[d]);
                }
            }
        }
    }

    void load_k(int pass_idx, int pos, int kv_h, float* out128) const {
        size_t hs = head_slot(pass_idx, pos, kv_h);
        if (kv_mode == 1) {
            const uint8_t* kp = k_q4.data() + hs * 64;
            for (int g = 0; g < 4; ++g) {
                float sk = fermion::fp16_to_fp32(k_sc[hs * 4 + g]);
                const uint8_t* pg = kp + g * 16;
                float* og = out128 + g * 32;
                for (int j = 0; j < 16; ++j) {
                    uint8_t b = pg[j];
                    og[2 * j] = static_cast<float>(static_cast<int>(b & 15u) - 8) * sk;
                    og[2 * j + 1] = static_cast<float>(static_cast<int>(b >> 4) - 8) * sk;
                }
            }
        } else if (kv_mode == 2) {
            const int8_t* kp = k_q8.data() + hs * HEAD_DIM;
            for (int g = 0; g < 4; ++g) {
                float sk = fermion::fp16_to_fp32(k_sc[hs * 4 + g]);
                const int8_t* pg = kp + g * 32;
                float* og = out128 + g * 32;
                for (int i = 0; i < 32; ++i) og[i] = static_cast<float>(pg[i]) * sk;
            }
        } else {
            const uint16_t* kp = k_f16.data() + hs * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; ++d) out128[d] = fermion::fp16_to_fp32(kp[d]);
        }
    }

    void load_v(int pass_idx, int pos, int kv_h, float* out128) const {
        size_t hs = head_slot(pass_idx, pos, kv_h);
        if (kv_mode == 1) {
            const uint8_t* vp = v_q4.data() + hs * 64;
            for (int g = 0; g < 4; ++g) {
                float sv = fermion::fp16_to_fp32(v_sc[hs * 4 + g]);
                const uint8_t* pg = vp + g * 16;
                float* og = out128 + g * 32;
                for (int j = 0; j < 16; ++j) {
                    uint8_t b = pg[j];
                    og[2 * j] = static_cast<float>(static_cast<int>(b & 15u) - 8) * sv;
                    og[2 * j + 1] = static_cast<float>(static_cast<int>(b >> 4) - 8) * sv;
                }
            }
        } else if (kv_mode == 2) {
            const int8_t* vp = v_q8.data() + hs * HEAD_DIM;
            for (int g = 0; g < 4; ++g) {
                float sv = fermion::fp16_to_fp32(v_sc[hs * 4 + g]);
                const int8_t* pg = vp + g * 32;
                float* og = out128 + g * 32;
                for (int i = 0; i < 32; ++i) og[i] = static_cast<float>(pg[i]) * sv;
            }
        } else {
            const uint16_t* vp = v_f16.data() + hs * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; ++d) out128[d] = fermion::fp16_to_fp32(vp[d]);
        }
    }
};

struct ConvSnapshot {
    std::vector<float> ck, cv, cpa, cpm;
    void save(const CpuState& st) {
        ck = st.conv_k;
        cv = st.conv_v;
        cpa = st.conv_pa;
        cpm = st.conv_pm;
    }
    void restore(CpuState& st) const {
        st.conv_k = ck;
        st.conv_v = cv;
        st.conv_pa = cpa;
        st.conv_pm = cpm;
    }
};

inline void run_layer_pass_batch(
    const fermion::WeightsFile& wf,
    const std::vector<MoeLayerIndex>& moe_idx,
    CpuState& st,
    int pass_idx,
    int li,
    int pos0,
    int B,
    std::vector<std::vector<float>>& blocks,
    const float* prev_loop_out_BxH,
    float* h_BxH,
    std::vector<ConvSnapshot>* out_snaps,
    const uint32_t* exp_cb_u32 = nullptr,
    ExpertCache* exp_cache = nullptr,
    const CpuR3Cache* r3_cache = nullptr
) {
    std::string ldot = "L" + std::to_string(li) + ".";
    std::string sl = "layers." + std::to_string(li) + ".";
    const bool boundary = is_boundary_layer(li);
    std::vector<float> h_entry(h_BxH, h_BxH + static_cast<size_t>(B) * HIDDEN);

    const auto* msg_q_te = wf.find("side", "message_input.query");
    const float* msg_q_base = msg_q_te ? reinterpret_cast<const float*>(wf.ptr(msg_q_te)) : nullptr;

    std::vector<float> h_att_q(static_cast<size_t>(B) * HIDDEN), h_att_k(static_cast<size_t>(B) * HIDDEN), h_att_v(static_cast<size_t>(B) * HIDDEN);
    const auto* att_q_te = wf.find("side", sl + "attention_input.query");
    const float* att_q = att_q_te ? reinterpret_cast<const float*>(wf.ptr(att_q_te)) : nullptr;
    if (att_q && att_q_te->nbytes >= static_cast<uint64_t>(3 * HIDDEN * sizeof(float))) {
        block_attn_res_batch(blocks, h_BxH, B, att_q + 0 * HIDDEN, h_att_q.data());
        block_attn_res_batch(blocks, h_BxH, B, att_q + 1 * HIDDEN, h_att_k.data());
        block_attn_res_batch(blocks, h_BxH, B, att_q + 2 * HIDDEN, h_att_v.data());
    } else {
        block_attn_res_batch(blocks, h_BxH, B, att_q, h_att_q.data());
        h_att_k = h_att_q;
        h_att_v = h_att_q;
    }

    const uint16_t* in_norm = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", sl + "input_layernorm.weight")));
    const uint16_t* q_norm_in = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", sl + "q_input_layernorm.weight")));
    const uint16_t* k_norm_in = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", sl + "k_input_layernorm.weight")));
    const uint16_t* v_norm_in = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", sl + "v_input_layernorm.weight")));

    std::vector<float> h_q_src(h_att_q), h_k_src(h_att_k), h_v_src(h_att_v);
    std::vector<float> prev_m_cached;
    if (li >= 6 && li < 18 && prev_loop_out_BxH != nullptr && msg_q_base) {
        int m_idx = li - 6;
        std::vector<std::vector<float>> msg_blocks;
        if (blocks.size() > 2) msg_blocks.assign(blocks.begin() + 2, blocks.end());
        std::vector<float> prev_q(static_cast<size_t>(B) * HIDDEN), prev_k(static_cast<size_t>(B) * HIDDEN), prev_v(static_cast<size_t>(B) * HIDDEN);
        prev_m_cached.resize(static_cast<size_t>(B) * HIDDEN);
        block_attn_res_batch(msg_blocks, prev_loop_out_BxH, B, msg_q_base + (m_idx * 4 + 0) * HIDDEN, prev_q.data());
        block_attn_res_batch(msg_blocks, prev_loop_out_BxH, B, msg_q_base + (m_idx * 4 + 1) * HIDDEN, prev_k.data());
        block_attn_res_batch(msg_blocks, prev_loop_out_BxH, B, msg_q_base + (m_idx * 4 + 2) * HIDDEN, prev_v.data());
        block_attn_res_batch(msg_blocks, prev_loop_out_BxH, B, msg_q_base + (m_idx * 4 + 3) * HIDDEN, prev_m_cached.data());
        run_message_gate_batch(wf, sl + "q_message_gate", h_att_q.data(), prev_q.data(), B, h_q_src.data());
        run_message_gate_batch(wf, sl + "k_message_gate", h_att_k.data(), prev_k.data(), B, h_k_src.data());
        run_message_gate_batch(wf, sl + "v_message_gate", h_att_v.data(), prev_v.data(), B, h_v_src.data());
    }

    std::vector<float> h_q(static_cast<size_t>(B) * HIDDEN), h_k(static_cast<size_t>(B) * HIDDEN), h_v(static_cast<size_t>(B) * HIDDEN);
    for (int t = 0; t < B; ++t) {
        size_t off = static_cast<size_t>(t) * HIDDEN;
        rmsnorm_bf16(h_q_src.data() + off, q_norm_in ? q_norm_in : in_norm, HIDDEN, h_q.data() + off);
        rmsnorm_bf16(h_k_src.data() + off, k_norm_in ? k_norm_in : in_norm, HIDDEN, h_k.data() + off);
        rmsnorm_bf16(h_v_src.data() + off, v_norm_in ? v_norm_in : in_norm, HIDDEN, h_v.data() + off);
    }

    std::vector<float> h_q_rot(h_q), h_k_rot(h_k), h_v_rot(h_v);
    for (int t = 0; t < B; ++t) {
        size_t off = static_cast<size_t>(t) * HIDDEN;
        if (r3_cache) {
            CpuR3Cache::apply(h_q_rot.data() + off, r3_cache->attn_in[li], false);
            CpuR3Cache::apply(h_k_rot.data() + off, r3_cache->attn_in[li], false);
            CpuR3Cache::apply(h_v_rot.data() + off, r3_cache->attn_in[li], false);
        } else {
            fermion::r3_apply_vec(h_q_rot.data() + off, li, "attn_in", HIDDEN, false, 256);
            fermion::r3_apply_vec(h_k_rot.data() + off, li, "attn_in", HIDDEN, false, 256);
            fermion::r3_apply_vec(h_v_rot.data() + off, li, "attn_in", HIDDEN, false, 256);
        }
    }

    std::vector<float> q(static_cast<size_t>(B) * Q_DIM), k(static_cast<size_t>(B) * KV_DIM), v(static_cast<size_t>(B) * KV_DIM);
    matvec_nf_batch(wf, ldot + "self_attn.q_proj.linear", h_q_rot.data(), B, Q_DIM, HIDDEN, q.data());
    matvec_nf_batch(wf, ldot + "self_attn.k_proj.linear", h_k_rot.data(), B, KV_DIM, HIDDEN, k.data());
    matvec_nf_batch(wf, ldot + "self_attn.v_proj.linear", h_v_rot.data(), B, KV_DIM, HIDDEN, v.data());

    const uint16_t* q_norm_w = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", sl + "self_attn.q_proj.norm.scale")));
    const auto* kw = wf.ptr(wf.find("side", sl + "self_attn.k_proj.sconv.conv1d.weight"));
    const auto* ksw = wf.ptr(wf.find("side", sl + "self_attn.k_proj.sconv.static_weight"));
    const auto* kwp = ksw ? wf.ptr(wf.find("side", sl + "self_attn.k_proj.sconv.weight_proj.weight")) : nullptr;
    const auto* vw = wf.ptr(wf.find("side", sl + "self_attn.v_proj.sconv.conv1d.weight"));
    const auto* vsw = wf.ptr(wf.find("side", sl + "self_attn.v_proj.sconv.static_weight"));
    const auto* vwp = vsw ? wf.ptr(wf.find("side", sl + "self_attn.v_proj.sconv.weight_proj.weight")) : nullptr;

    for (int t = 0; t < B; ++t) {
        int pos = pos0 + t;
        float* qt = q.data() + static_cast<size_t>(t) * Q_DIM;
        float* kt = k.data() + static_cast<size_t>(t) * KV_DIM;
        float* vt = v.data() + static_cast<size_t>(t) * KV_DIM;
        if (q_norm_w) {
            for (int i = 0; i < Q_DIM; ++i) qt[i] *= fermion::bf16_to_fp32(q_norm_w[i]);
        }
        if (kw) step_conv1d_f32(st.conv_k.data() + pass_idx * KV_DIM * 4, reinterpret_cast<const float*>(kw), KV_DIM, kt);
        else if (ksw) step_dynamic_conv1d_f32(st.conv_k.data() + pass_idx * KV_DIM * 4, reinterpret_cast<const uint16_t*>(ksw), reinterpret_cast<const uint16_t*>(kwp), h_k.data() + static_cast<size_t>(t) * HIDDEN, kt);
        if (vw) step_conv1d_f32(st.conv_v.data() + pass_idx * KV_DIM * 4, reinterpret_cast<const float*>(vw), KV_DIM, vt);
        else if (vsw) step_dynamic_conv1d_f32(st.conv_v.data() + pass_idx * KV_DIM * 4, reinterpret_cast<const uint16_t*>(vsw), reinterpret_cast<const uint16_t*>(vwp), h_v.data() + static_cast<size_t>(t) * HIDDEN, vt);

        if (out_snaps) {
            size_t off = static_cast<size_t>(pass_idx) * KV_DIM * 4;
            std::memcpy((*out_snaps)[t].ck.data() + off, st.conv_k.data() + off, KV_DIM * 4 * sizeof(float));
            std::memcpy((*out_snaps)[t].cv.data() + off, st.conv_v.data() + off, KV_DIM * 4 * sizeof(float));
        }

        for (int head = 0; head < N_KV_HEADS; ++head) {
            rmsnorm_bf16(vt + head * HEAD_DIM, nullptr, HEAD_DIM, vt + head * HEAD_DIM, true);
        }
        const float log_scale = 1.0f + LOG_SCALE_ALPHA * std::log(std::max(1.0f, static_cast<float>(pos + 1) / LOG_SCALE_N_FLOOR));
        for (int head = 0; head < N_HEADS; ++head) {
            float* qh = qt + head * HEAD_DIM;
            l2_clip(qh, HEAD_DIM, QK_L2_CLIP);
            if (log_scale != 1.0f) for (int d = 0; d < HEAD_DIM; ++d) qh[d] *= log_scale;
        }
        for (int head = 0; head < N_KV_HEADS; ++head) l2_clip(kt + head * HEAD_DIM, HEAD_DIM, QK_L2_CLIP);
        st.store_kv(pass_idx, pos, kt, vt);
    }

    std::vector<float> rpb_q(static_cast<size_t>(B) * N_HEADS * D_REL, 0.0f);
    matvec_nf_batch(wf, ldot + "self_attn.relative_position_bias.linear", h_q_rot.data(), B, N_HEADS * D_REL, HIDDEN, rpb_q.data());
    const uint16_t* rpb_norm = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", sl + "self_attn.relative_position_bias.norm.scale")));
    const uint16_t* rpb_proj = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", sl + "self_attn.relative_position_bias.proj")));
    for (int t = 0; t < B; ++t) {
        int pos = pos0 + t;
        float* rt = rpb_q.data() + static_cast<size_t>(t) * N_HEADS * D_REL;
        if (rpb_norm) for (int i = 0; i < N_HEADS * D_REL; ++i) rt[i] *= fermion::bf16_to_fp32(rpb_norm[i]);
        const float log_scale = 1.0f + LOG_SCALE_ALPHA * std::log(std::max(1.0f, static_cast<float>(pos + 1) / LOG_SCALE_N_FLOOR));
        for (int head = 0; head < N_HEADS; ++head) {
            float* rq = rt + head * D_REL;
            l2_clip(rq, D_REL, RPB_L2_CLIP);
            if (log_scale != 1.0f) for (int d = 0; d < D_REL; ++d) rq[d] *= log_scale;
        }
    }

    const uint16_t* sink_w = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", sl + "self_attn.sink_proj.weight")));
    std::vector<float> attn_out(static_cast<size_t>(B) * Q_DIM, 0.0f);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    const bool local_l = is_local_layer(li);

    #pragma omp parallel for collapse(2) schedule(dynamic, 2)
    for (int t = 0; t < B; ++t) {
        for (int kv_h = 0; kv_h < N_KV_HEADS; ++kv_h) {
            int pos = pos0 + t;
            int p_start = local_l ? std::max(0, pos - SLIDING_WINDOW + 1) : 0;
            int n_ctx = pos - p_start + 1;
            int head_base = kv_h * GQA_RATIO;
            const float* hqt = h_q.data() + static_cast<size_t>(t) * HIDDEN;
            const float* qh[GQA_RATIO];
            const float* rq[GQA_RATIO];
            std::vector<float> scores[GQA_RATIO];
            float max_s[GQA_RATIO];
            for (int gq = 0; gq < GQA_RATIO; ++gq) {
                int head = head_base + gq;
                qh[gq] = q.data() + (static_cast<size_t>(t) * N_HEADS + head) * HEAD_DIM;
                rq[gq] = rpb_q.data() + (static_cast<size_t>(t) * N_HEADS + head) * D_REL;
                scores[gq].resize(n_ctx + 1);
                max_s[gq] = -1e30f;
            }
            float kh[HEAD_DIM], vh[HEAD_DIM], rp_row[D_REL];
            for (int idx = 0; idx < n_ctx; ++idx) {
                int p = p_start + idx;
                st.load_k(pass_idx, p, kv_h, kh);
                int delta = pos - p;
                bool has_rpb = (rpb_proj && delta >= 0 && delta < REL_EXTENT);
                if (has_rpb) {
                    for (int r = 0; r < D_REL; ++r) rp_row[r] = fermion::bf16_to_fp32(rpb_proj[r * REL_EXTENT + delta]);
                }
                for (int gq = 0; gq < GQA_RATIO; ++gq) {
                    float dot = dot_f32(qh[gq], kh, HEAD_DIM);
                    float rpb_b = 0.0f;
                    if (has_rpb) {
                        for (int r = 0; r < D_REL; ++r) rpb_b += rq[gq][r] * rp_row[r];
                    }
                    float s = dot * inv_sqrt_d + rpb_b;
                    scores[gq][idx] = s;
                    if (s > max_s[gq]) max_s[gq] = s;
                }
            }
            float sum_e[GQA_RATIO];
            for (int gq = 0; gq < GQA_RATIO; ++gq) {
                int head = head_base + gq;
                float sink_logit = 0.0f;
                if (sink_w) {
                    const uint16_t* sw = sink_w + head * HIDDEN;
                    for (int i = 0; i < HIDDEN; ++i) sink_logit += fermion::bf16_to_fp32(sw[i]) * hqt[i];
                }
                scores[gq][n_ctx] = sink_logit;
                if (sink_logit > max_s[gq]) max_s[gq] = sink_logit;
                float se = 0.0f;
                for (int idx = 0; idx <= n_ctx; ++idx) {
                    float e = std::exp(scores[gq][idx] - max_s[gq]);
                    scores[gq][idx] = e;
                    se += e;
                }
                sum_e[gq] = se;
            }
            for (int idx = 0; idx < n_ctx; ++idx) {
                int p = p_start + idx;
                st.load_v(pass_idx, p, kv_h, vh);
                for (int gq = 0; gq < GQA_RATIO; ++gq) {
                    float prob = scores[gq][idx] / sum_e[gq];
                    float* oh = attn_out.data() + (static_cast<size_t>(t) * N_HEADS + (head_base + gq)) * HEAD_DIM;
                    for (int d = 0; d < HEAD_DIM; ++d) oh[d] += prob * vh[d];
                }
            }
        }
    }

    std::vector<float> o_gate_out(static_cast<size_t>(B) * Q_DIM), o_proj_out(static_cast<size_t>(B) * HIDDEN);
    matvec_nf_batch(wf, ldot + "self_attn.o_proj.gate_proj", h_q_rot.data(), B, Q_DIM, HIDDEN, o_gate_out.data());
    for (size_t i = 0; i < attn_out.size(); ++i) attn_out[i] *= sigmoid(o_gate_out[i]);
    for (int t = 0; t < B; ++t) {
        if (r3_cache) CpuR3Cache::apply(attn_out.data() + static_cast<size_t>(t) * Q_DIM, r3_cache->o_in[li], false);
        else fermion::r3_apply_vec(attn_out.data() + static_cast<size_t>(t) * Q_DIM, li, "o_in", Q_DIM, false, 1024);
    }
    matvec_nf_batch(wf, ldot + "self_attn.o_proj.linear", attn_out.data(), B, HIDDEN, Q_DIM, o_proj_out.data());
    const auto* paw = wf.ptr(wf.find("side", sl + "post_attention_convolution.conv1d.weight"));
    for (int t = 0; t < B; ++t) {
        if (paw) step_conv1d_f32(st.conv_pa.data() + pass_idx * HIDDEN * 4, reinterpret_cast<const float*>(paw), HIDDEN, o_proj_out.data() + static_cast<size_t>(t) * HIDDEN);
        if (out_snaps) {
            size_t off = static_cast<size_t>(pass_idx) * HIDDEN * 4;
            std::memcpy((*out_snaps)[t].cpa.data() + off, st.conv_pa.data() + off, HIDDEN * 4 * sizeof(float));
        }
    }
    if (boundary) {
        blocks.push_back(std::move(h_entry));
        std::memcpy(h_BxH, o_proj_out.data(), static_cast<size_t>(B) * HIDDEN * sizeof(float));
    } else {
        for (size_t i = 0; i < static_cast<size_t>(B) * HIDDEN; ++i) h_BxH[i] += o_proj_out[i];
    }

    std::vector<float> h_mlp_in(static_cast<size_t>(B) * HIDDEN), h_mlp_src(static_cast<size_t>(B) * HIDDEN), h_mlp(static_cast<size_t>(B) * HIDDEN);
    const float* mlp_q = reinterpret_cast<const float*>(wf.ptr(wf.find("side", sl + "mlp_input.query")));
    block_attn_res_batch(blocks, h_BxH, B, mlp_q, h_mlp_in.data());
    if (!prev_m_cached.empty()) {
        run_message_gate_batch(wf, sl + "mlp_message_gate", h_mlp_in.data(), prev_m_cached.data(), B, h_mlp_src.data());
    } else {
        std::memcpy(h_mlp_src.data(), h_mlp_in.data(), static_cast<size_t>(B) * HIDDEN * sizeof(float));
    }

    const auto* pa_norm = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", sl + "post_attention_layernorm.weight")));
    for (int t = 0; t < B; ++t) {
        rmsnorm_bf16(h_mlp_src.data() + static_cast<size_t>(t) * HIDDEN, pa_norm, HIDDEN, h_mlp.data() + static_cast<size_t>(t) * HIDDEN);
    }

    std::vector<float> gate_logits(static_cast<size_t>(B) * N_EXPERTS);
    matvec_q8_g64_batch(wf, "side", sl + "mlp.gate.weight", N_EXPERTS, HIDDEN, h_mlp.data(), B, gate_logits.data());
    const auto* ebias_te = wf.find("bias", "e_score_correction_bias");
    const float* ebias = ebias_te ? reinterpret_cast<const float*>(wf.ptr(ebias_te)) + li * N_EXPERTS : nullptr;

    std::vector<float> y_moe(static_cast<size_t>(B) * HIDDEN, 0.0f);
    run_moe_batch(wf, moe_idx[li], li, h_mlp.data(), gate_logits.data(), ebias, B, y_moe.data(), exp_cb_u32, exp_cache, r3_cache);

    const auto* pmw = wf.ptr(wf.find("side", sl + "post_mlp_convolution.conv1d.weight"));
    for (int t = 0; t < B; ++t) {
        if (pmw) step_conv1d_f32(st.conv_pm.data() + pass_idx * HIDDEN * 4, reinterpret_cast<const float*>(pmw), HIDDEN, y_moe.data() + static_cast<size_t>(t) * HIDDEN);
        if (out_snaps) {
            size_t off = static_cast<size_t>(pass_idx) * HIDDEN * 4;
            std::memcpy((*out_snaps)[t].cpm.data() + off, st.conv_pm.data() + off, HIDDEN * 4 * sizeof(float));
        }
    }
    for (size_t i = 0; i < static_cast<size_t>(B) * HIDDEN; ++i) h_BxH[i] += y_moe[i];
}

inline void sample_argmax_head_batch(
    const fermion::WeightsFile& wf, const float* h_finals, int n_vecs, int* best_ids,
    const CpuCodebooks* cbs = nullptr, CpuHeadAccel* accel = nullptr, const CpuR3Cache* r3_cache = nullptr
) {
    std::vector<float> h_rots(static_cast<size_t>(n_vecs) * HIDDEN);
    std::vector<int8_t> h_rot_q8(static_cast<size_t>(n_vecs) * HIDDEN);
    std::vector<float> h_rot_sc(n_vecs, 1.0f);
    std::vector<float> h_norms(n_vecs, 0.0f);
    for (int v = 0; v < n_vecs; ++v) {
        float* dst = h_rots.data() + static_cast<size_t>(v) * HIDDEN;
        std::memcpy(dst, h_finals + static_cast<size_t>(v) * HIDDEN, HIDDEN * sizeof(float));
        if (r3_cache) CpuR3Cache::apply(dst, r3_cache->head, false);
        else fermion::r3_apply_vec(dst, 0, "v51_head", HIDDEN, false, 256);
        h_rot_sc[v] = quantize_row_i8(dst, HIDDEN, h_rot_q8.data() + static_cast<size_t>(v) * HIDDEN);
        h_norms[v] = std::sqrt(dot_f32(dst, dst, HIDDEN));
    }
    const auto& hi = wf.head_idx;
    const int vb_start = hi.meta.vb_start;
    std::vector<float> best_dots(n_vecs, -1e30f);
    std::fill(best_ids, best_ids + n_vecs, 0);

    const bool use_fast = (cbs != nullptr && !cbs->vocab_cb_u32.empty());
    if (!use_fast || !accel) {
        #pragma omp parallel
        {
            std::vector<int> local_id(n_vecs, 0);
            std::vector<float> local_max(n_vecs, -1e30f);
            std::vector<float> row(HIDDEN);
            #pragma omp for schedule(static, 512) nowait
            for (int tid = 0; tid < VOCAB_SIZE; ++tid) {
                fermion::vocab_decode_row(hi, tid, wf.vocab_cb.data(), row.data());
                const float* h_src = (tid < vb_start) ? h_rots.data() : h_finals;
                for (int v = 0; v < n_vecs; ++v) {
                    const float* hv = h_src + static_cast<size_t>(v) * HIDDEN;
                    float dot = dot_f32(row.data(), hv, HIDDEN);
                    if (dot > local_max[v]) { local_max[v] = dot; local_id[v] = tid; }
                }
            }
            #pragma omp critical
            {
                for (int v = 0; v < n_vecs; ++v) {
                    if (local_max[v] > best_dots[v]) { best_dots[v] = local_max[v]; best_ids[v] = local_id[v]; }
                }
            }
        }
        return;
    }

    const bool build_norms = !accel->norms_ready;
    if (build_norms) accel->row_norm.assign(VOCAB_SIZE, 0.0f);

    // Pass 1: frequent q4 tier (tier==0) + vb_start..VOCAB_SIZE to set tight best_dots lower bound
    #pragma omp parallel
    {
        std::vector<int> local_id(n_vecs, 0);
        std::vector<float> local_max(n_vecs, -1e30f);
        std::vector<float> row(HIDDEN);
        #pragma omp for schedule(static, 512) nowait
        for (int tid = 0; tid < VOCAB_SIZE; ++tid) {
            bool is_p1 = (tid >= vb_start) || (((hi.base[tid >> 2] >> ((tid & 3) * 2)) & 3) == 0);
            if (!is_p1) continue;
            const float* h_src = (tid < vb_start) ? h_rots.data() : h_finals;
            if (build_norms) {
                fermion::vocab_decode_row(hi, tid, wf.vocab_cb.data(), row.data());
                accel->row_norm[tid] = std::sqrt(dot_f32(row.data(), row.data(), HIDDEN));
                for (int v = 0; v < n_vecs; ++v) {
                    float dot = dot_f32(row.data(), h_src + static_cast<size_t>(v) * HIDDEN, HIDDEN);
                    if (dot > local_max[v]) { local_max[v] = dot; local_id[v] = tid; }
                }
            } else {
                for (int v = 0; v < n_vecs; ++v) {
                    float dot = vocab_dot_fast(wf, cbs->vocab_cb_u32.data(), tid,
                        h_rots.data() + static_cast<size_t>(v) * HIDDEN,
                        h_rot_q8.data() + static_cast<size_t>(v) * HIDDEN,
                        h_rot_sc[v],
                        h_finals + static_cast<size_t>(v) * HIDDEN);
                    if (dot > local_max[v]) { local_max[v] = dot; local_id[v] = tid; }
                }
            }
        }
        #pragma omp critical
        {
            for (int v = 0; v < n_vecs; ++v) {
                if (local_max[v] > best_dots[v]) { best_dots[v] = local_max[v]; best_ids[v] = local_id[v]; }
            }
        }
    }

    // Pass 2: q3 (tier==1) + Trellis tail (tier==2) with exact Cauchy-Schwarz pruning + int8 filter + exact verify
    #pragma omp parallel
    {
        std::vector<int> local_id(best_ids, best_ids + n_vecs);
        std::vector<float> local_max(best_dots);
        std::vector<float> row(HIDDEN);
        int8_t w_i8[HIDDEN];
        #pragma omp for schedule(static, 512) nowait
        for (int tid = 0; tid < vb_start; ++tid) {
            uint8_t tier = (hi.base[tid >> 2] >> ((tid & 3) * 2)) & 3;
            if (tier == 0) continue;
            if (build_norms) {
                fermion::vocab_decode_row(hi, tid, wf.vocab_cb.data(), row.data());
                accel->row_norm[tid] = std::sqrt(dot_f32(row.data(), row.data(), HIDDEN));
                for (int v = 0; v < n_vecs; ++v) {
                    float dot = dot_f32(row.data(), h_rots.data() + static_cast<size_t>(v) * HIDDEN, HIDDEN);
                    if (dot > local_max[v]) { local_max[v] = dot; local_id[v] = tid; }
                }
            } else {
                float rn = accel->row_norm[tid];
                bool can_prune = true;
                for (int v = 0; v < n_vecs; ++v) {
                    if (rn * h_norms[v] > local_max[v]) { can_prune = false; break; }
                }
                if (can_prune) continue;
                if (tier == 1) {
                    uint32_t rk = hi.rank_in_tier[tid];
                    uint64_t row_q_bytes = (HIDDEN * 3) / 8;
                    uint64_t row_sc_bytes = (HIDDEN / hi.meta.q3_g) * 2;
                    const uint8_t* q_ptr = hi.base + hi.off_q3 + static_cast<uint64_t>(rk) * row_q_bytes;
                    const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(hi.base + hi.off_q3 + static_cast<uint64_t>(hi.meta.n_q3) * row_q_bytes + static_cast<uint64_t>(rk) * row_sc_bytes);
                    for (int v = 0; v < n_vecs; ++v) {
                        if (rn * h_norms[v] <= local_max[v]) continue;
                        float dot = vec_dot_nf3(q_ptr, sc_ptr, h_rots.data() + static_cast<size_t>(v) * HIDDEN, HIDDEN, hi.meta.q3_g);
                        if (dot > local_max[v]) { local_max[v] = dot; local_id[v] = tid; }
                    }
                } else {
                    uint32_t rk = hi.rank_in_tier[tid];
                    int n_tiles = HIDDEN / 576;
                    uint64_t row_p_bytes = static_cast<uint64_t>(n_tiles) * 18 * hi.meta.tail_r;
                    const uint8_t* p_ptr = hi.base + hi.off_tail + static_cast<uint64_t>(rk) * row_p_bytes;
                    const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(hi.base + hi.off_tail + static_cast<uint64_t>(hi.meta.n_tail) * row_p_bytes) + rk;
                    float alpha = fermion::fp16_to_fp32(*a_ptr) * (1.0f / 36.0f);
                    unpack_trellis_i8_row(p_ptr, hi.meta.tail_r, n_tiles, cbs->vocab_cb_u32.data(), w_i8);
                    bool need_exact = false;
                    for (int v = 0; v < n_vecs; ++v) {
                        if (rn * h_norms[v] <= local_max[v]) continue;
                        float est = static_cast<float>(dot_i8(w_i8, h_rot_q8.data() + static_cast<size_t>(v) * HIDDEN, HIDDEN)) * (alpha * h_rot_sc[v]);
                        if (est > local_max[v] - 2.0f) { need_exact = true; break; }
                    }
                    if (need_exact) {
                        fermion::vocab_decode_row(hi, tid, wf.vocab_cb.data(), row.data());
                        for (int v = 0; v < n_vecs; ++v) {
                            if (rn * h_norms[v] <= local_max[v]) continue;
                            float dot = dot_f32(row.data(), h_rots.data() + static_cast<size_t>(v) * HIDDEN, HIDDEN);
                            if (dot > local_max[v]) { local_max[v] = dot; local_id[v] = tid; }
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int v = 0; v < n_vecs; ++v) {
                if (local_max[v] > best_dots[v]) { best_dots[v] = local_max[v]; best_ids[v] = local_id[v]; }
            }
        }
    }
    if (build_norms) accel->norms_ready = true;
}

inline int sample_argmax_head(
    const fermion::WeightsFile& wf, const float* h_final_in,
    const CpuCodebooks* cbs = nullptr, CpuHeadAccel* accel = nullptr, const CpuR3Cache* r3_cache = nullptr
) {
    int id = 0;
    sample_argmax_head_batch(wf, h_final_in, 1, &id, cbs, accel, r3_cache);
    return id;
}

inline void compute_logits_batch(
    const fermion::WeightsFile& wf, const float* h_finals, int n_vecs, float* out_logits,
    const CpuCodebooks* cbs = nullptr, const CpuR3Cache* r3_cache = nullptr
) {
    std::vector<float> h_rots(static_cast<size_t>(n_vecs) * HIDDEN);
    std::vector<int8_t> h_rot_q8(static_cast<size_t>(n_vecs) * HIDDEN);
    std::vector<float> h_rot_sc(n_vecs, 1.0f);
    for (int v = 0; v < n_vecs; ++v) {
        float* dst = h_rots.data() + static_cast<size_t>(v) * HIDDEN;
        std::memcpy(dst, h_finals + static_cast<size_t>(v) * HIDDEN, HIDDEN * sizeof(float));
        if (r3_cache) CpuR3Cache::apply(dst, r3_cache->head, false);
        else fermion::r3_apply_vec(dst, 0, "v51_head", HIDDEN, false, 256);
        if (cbs && !cbs->vocab_cb_u32.empty()) {
            h_rot_sc[v] = quantize_row_i8(dst, HIDDEN, h_rot_q8.data() + static_cast<size_t>(v) * HIDDEN);
        }
    }
    const bool use_fast = (cbs != nullptr && !cbs->vocab_cb_u32.empty());
    const int vb_start = wf.head_idx.meta.vb_start;
    #pragma omp parallel
    {
        std::vector<float> row(HIDDEN);
        #pragma omp for schedule(static, 512) nowait
        for (int tid = 0; tid < VOCAB_SIZE; ++tid) {
            if (use_fast) {
                for (int v = 0; v < n_vecs; ++v) {
                    out_logits[static_cast<size_t>(v) * VOCAB_SIZE + tid] = vocab_dot_fast(
                        wf, cbs->vocab_cb_u32.data(), tid,
                        h_rots.data() + static_cast<size_t>(v) * HIDDEN,
                        h_rot_q8.data() + static_cast<size_t>(v) * HIDDEN,
                        h_rot_sc[v],
                        h_finals + static_cast<size_t>(v) * HIDDEN);
                }
            } else {
                fermion::vocab_decode_row(wf.head_idx, tid, wf.vocab_cb.data(), row.data());
                const float* h_src = (tid < vb_start) ? h_rots.data() : h_finals;
                for (int v = 0; v < n_vecs; ++v) {
                    out_logits[static_cast<size_t>(v) * VOCAB_SIZE + tid] = dot_f32(row.data(), h_src + static_cast<size_t>(v) * HIDDEN, HIDDEN);
                }
            }
        }
    }
}

inline void matvec_draft_nf4_batch(const fermion::DraftFile& df, const std::string& name, const float* X, int B, int rows, int cols, float* out) {
    const auto* de = df.find(name);
    if (!de) {
        std::fill(out, out + static_cast<size_t>(B) * rows, 0.0f);
        return;
    }
    const uint8_t* raw = df.ptr(de);
    const size_t q_bytes = static_cast<size_t>(rows) * cols / 2;
    const size_t row_q_bytes = static_cast<size_t>(cols) / 2;
    const size_t row_sc_elems = static_cast<size_t>(cols) / 128;
    const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(raw + q_bytes);
    if (B == 1) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            out[r] = vec_dot_nf4(raw + r * row_q_bytes, sc_ptr + r * row_sc_elems, X, cols, 128);
        }
        return;
    }
    #pragma omp parallel
    {
        std::vector<float> w_row(cols);
        #pragma omp for schedule(static) nowait
        for (int r = 0; r < rows; ++r) {
            fermion::dequant_nf_row(raw + r * row_q_bytes, sc_ptr + r * row_sc_elems, cols, 4, 128, w_row.data());
            int t = 0;
            for (; t + 3 < B; t += 4) {
                float d4[4];
                dot4_f32(w_row.data(),
                    X + static_cast<size_t>(t + 0) * cols,
                    X + static_cast<size_t>(t + 1) * cols,
                    X + static_cast<size_t>(t + 2) * cols,
                    X + static_cast<size_t>(t + 3) * cols,
                    cols, d4);
                out[static_cast<size_t>(t + 0) * rows + r] = d4[0];
                out[static_cast<size_t>(t + 1) * rows + r] = d4[1];
                out[static_cast<size_t>(t + 2) * rows + r] = d4[2];
                out[static_cast<size_t>(t + 3) * rows + r] = d4[3];
            }
            for (; t < B; ++t) {
                out[static_cast<size_t>(t) * rows + r] = dot_f32(w_row.data(), X + static_cast<size_t>(t) * cols, cols);
            }
        }
    }
}

inline void matvec_draft_nf4(const fermion::DraftFile& df, const std::string& name, const float* x, int rows, int cols, float* out) {
    matvec_draft_nf4_batch(df, name, x, 1, rows, cols, out);
}

inline void draft_rope(float* x, int n_heads, int pos) {
    for (int h = 0; h < n_heads; ++h) {
        float* xh = x + h * HEAD_DIM;
        for (int d = 0; d < HEAD_DIM / 2; ++d) {
            float angle = static_cast<float>(pos) / std::pow(ROPE_THETA, (2.0f * d) / static_cast<float>(HEAD_DIM));
            float c = std::cos(angle);
            float s = std::sin(angle);
            float x0 = xh[d];
            float x1 = xh[d + HEAD_DIM / 2];
            xh[d] = x0 * c - x1 * s;
            xh[d + HEAD_DIM / 2] = x1 * c + x0 * s;
        }
    }
}

inline void draft_mix(const fermion::DraftFile& df, const float* taps_4xH, int row, const uint16_t* norm_w, float* out) {
    const float* fuse = reinterpret_cast<const float*>(df.ptr(df.find("fuse_ch_weight")));
    std::vector<float> acc(HIDDEN, 0.0f), tmp(HIDDEN);
    for (int t = 0; t < 4; ++t) {
        const uint16_t* tw = reinterpret_cast<const uint16_t*>(df.ptr(df.find("tap_norms." + std::to_string(t) + ".weight")));
        rmsnorm_bf16(taps_4xH + t * HIDDEN, tw, HIDDEN, tmp.data());
        const float* fw = fuse + (row * 4 + t) * HIDDEN;
        for (int c = 0; c < HIDDEN; ++c) acc[c] += tmp[c] * fw[c];
    }
    rmsnorm_bf16(acc.data(), norm_w, HIDDEN, out);
}

struct DraftState {
    std::vector<float> ck[DRAFT_LAYERS], cv[DRAFT_LAYERS];
    std::vector<uint8_t> ctx_valid[DRAFT_LAYERS];
    std::vector<float> last_tap, a_prev;

    void init() {
        for (int li = 0; li < DRAFT_LAYERS; ++li) {
            int cap = DRAFT_WIN[li] + DRAFT_MAX_STEPS;
            ck[li].assign(static_cast<size_t>(cap) * KV_DIM, 0.0f);
            cv[li].assign(static_cast<size_t>(cap) * KV_DIM, 0.0f);
            ctx_valid[li].assign(DRAFT_WIN[li], 0);
        }
        last_tap.assign(4 * HIDDEN, 0.0f);
        a_prev.assign(HIDDEN, 0.0f);
    }

    void reset() {
        for (int li = 0; li < DRAFT_LAYERS; ++li) {
            std::fill(ck[li].begin(), ck[li].end(), 0.0f);
            std::fill(cv[li].begin(), cv[li].end(), 0.0f);
            std::fill(ctx_valid[li].begin(), ctx_valid[li].end(), 0);
        }
        std::fill(last_tap.begin(), last_tap.end(), 0.0f);
        std::fill(a_prev.begin(), a_prev.end(), 0.0f);
    }

    void append_ctx_batch(const fermion::DraftFile& df, const float* taps_Bx4xH, int pos0, int B) {
        if (B <= 0) return;
        std::vector<float> mixed(static_cast<size_t>(B) * HIDDEN), k(static_cast<size_t>(B) * KV_DIM), v(static_cast<size_t>(B) * KV_DIM);
        for (int li = 0; li < DRAFT_LAYERS; ++li) {
            std::string lp = "layers." + std::to_string(li) + ".";
            const uint16_t* dfl = reinterpret_cast<const uint16_t*>(df.ptr(df.find(lp + "dflare_norm.weight")));
            const uint16_t* kcn = reinterpret_cast<const uint16_t*>(df.ptr(df.find(lp + "self_attn.k_norm_ctx.weight")));
            for (int t = 0; t < B; ++t) {
                draft_mix(df, taps_Bx4xH + static_cast<size_t>(t) * 4 * HIDDEN, li + 1, dfl, mixed.data() + static_cast<size_t>(t) * HIDDEN);
            }
            matvec_draft_nf4_batch(df, lp + "self_attn.k_proj_ctx.weight", mixed.data(), B, KV_DIM, HIDDEN, k.data());
            matvec_draft_nf4_batch(df, lp + "self_attn.v_proj_ctx.weight", mixed.data(), B, KV_DIM, HIDDEN, v.data());
            for (int t = 0; t < B; ++t) {
                float* kt = k.data() + static_cast<size_t>(t) * KV_DIM;
                float* vt = v.data() + static_cast<size_t>(t) * KV_DIM;
                for (int h = 0; h < N_KV_HEADS; ++h) rmsnorm_bf16(kt + h * HEAD_DIM, kcn, HEAD_DIM, kt + h * HEAD_DIM);
                draft_rope(kt, N_KV_HEADS, pos0 + t);
                int slot = (pos0 + t) % DRAFT_WIN[li];
                std::memcpy(ck[li].data() + static_cast<size_t>(slot) * KV_DIM, kt, KV_DIM * sizeof(float));
                std::memcpy(cv[li].data() + static_cast<size_t>(slot) * KV_DIM, vt, KV_DIM * sizeof(float));
                ctx_valid[li][slot] = 1;
            }
        }
        std::memcpy(last_tap.data(), taps_Bx4xH + static_cast<size_t>(B - 1) * 4 * HIDDEN, 4 * HIDDEN * sizeof(float));
    }

    void append_ctx(const fermion::DraftFile& df, const float* taps_4xH, int pos) {
        append_ctx_batch(df, taps_4xH, pos, 1);
    }

    void step_hidden(const fermion::WeightsFile& wf, const fermion::DraftFile& df, const uint16_t* emb_norm, int tok, int pos, int step_idx, float* out_hidden) {
        std::vector<float> emb(HIDDEN), x(HIDDEN), tmp(HIDDEN), h(HIDDEN);
        fermion::vocab_decode_row(wf.embed_idx, tok, wf.vocab_cb.data(), emb.data());
        if (tok < wf.embed_idx.meta.vb_start) fermion::r3_apply_vec(emb.data(), 0, "v51_embed", HIDDEN, true, 256);
        rmsnorm_bf16(emb.data(), emb_norm, HIDDEN, emb.data());

        const uint16_t* sb = reinterpret_cast<const uint16_t*>(df.ptr(df.find("step_bias")));
        for (int c = 0; c < HIDDEN; ++c) x[c] = emb[c] + fermion::bf16_to_fp32(sb[c]);

        if (step_idx == 0) {
            const uint16_t* in_dfl = reinterpret_cast<const uint16_t*>(df.ptr(df.find("input_dflare_norm.weight")));
            const uint16_t* gt = reinterpret_cast<const uint16_t*>(df.ptr(df.find("gate_tgt")));
            draft_mix(df, last_tap.data(), 0, in_dfl, tmp.data());
            for (int c = 0; c < HIDDEN; ++c) x[c] += fermion::bf16_to_fp32(gt[c]) * tmp[c];
        } else {
            const uint16_t* rec_w = reinterpret_cast<const uint16_t*>(df.ptr(df.find("rec_norm.weight")));
            const uint16_t* gr = reinterpret_cast<const uint16_t*>(df.ptr(df.find("gate_rec")));
            rmsnorm_bf16(a_prev.data(), rec_w, HIDDEN, tmp.data());
            for (int c = 0; c < HIDDEN; ++c) x[c] += fermion::bf16_to_fp32(gr[c]) * tmp[c];
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
        std::vector<float> q(Q_DIM), k(KV_DIM), v(KV_DIM), attn_out(Q_DIM), o_out(HIDDEN);
        std::vector<float> gate(DRAFT_INTER), up(DRAFT_INTER), d_out(HIDDEN);
        for (int li = 0; li < DRAFT_LAYERS; ++li) {
            std::string lp = "layers." + std::to_string(li) + ".";
            const uint16_t* in_ln = reinterpret_cast<const uint16_t*>(df.ptr(df.find(lp + "input_layernorm.weight")));
            const uint16_t* post_ln = reinterpret_cast<const uint16_t*>(df.ptr(df.find(lp + "post_attention_layernorm.weight")));
            const uint16_t* qn = reinterpret_cast<const uint16_t*>(df.ptr(df.find(lp + "self_attn.q_norm.weight")));
            const uint16_t* kn = reinterpret_cast<const uint16_t*>(df.ptr(df.find(lp + "self_attn.k_norm.weight")));

            rmsnorm_bf16(x.data(), in_ln, HIDDEN, h.data());
            matvec_draft_nf4(df, lp + "self_attn.q_proj.weight", h.data(), Q_DIM, HIDDEN, q.data());
            matvec_draft_nf4(df, lp + "self_attn.k_proj.weight", h.data(), KV_DIM, HIDDEN, k.data());
            matvec_draft_nf4(df, lp + "self_attn.v_proj.weight", h.data(), KV_DIM, HIDDEN, v.data());

            for (int head = 0; head < N_HEADS; ++head) rmsnorm_bf16(q.data() + head * HEAD_DIM, qn, HEAD_DIM, q.data() + head * HEAD_DIM);
            for (int head = 0; head < N_KV_HEADS; ++head) rmsnorm_bf16(k.data() + head * HEAD_DIM, kn, HEAD_DIM, k.data() + head * HEAD_DIM);
            draft_rope(q.data(), N_HEADS, pos);
            draft_rope(k.data(), N_KV_HEADS, pos);

            int rec_slot = DRAFT_WIN[li] + step_idx;
            std::memcpy(ck[li].data() + static_cast<size_t>(rec_slot) * KV_DIM, k.data(), KV_DIM * sizeof(float));
            std::memcpy(cv[li].data() + static_cast<size_t>(rec_slot) * KV_DIM, v.data(), KV_DIM * sizeof(float));

            std::vector<int> valid_slots;
            valid_slots.reserve(DRAFT_WIN[li] + step_idx + 1);
            for (int s = 0; s < DRAFT_WIN[li]; ++s) if (ctx_valid[li][s]) valid_slots.push_back(s);
            for (int s = 0; s <= step_idx; ++s) valid_slots.push_back(DRAFT_WIN[li] + s);

            std::fill(attn_out.begin(), attn_out.end(), 0.0f);
            #pragma omp parallel for schedule(static)
            for (int head = 0; head < N_HEADS; ++head) {
                int kv_h = head / GQA_RATIO;
                const float* qh = q.data() + head * HEAD_DIM;
                std::vector<float> scores(valid_slots.size());
                float max_s = -1e30f;
                for (size_t idx = 0; idx < valid_slots.size(); ++idx) {
                    const float* kh = ck[li].data() + static_cast<size_t>(valid_slots[idx]) * KV_DIM + kv_h * HEAD_DIM;
                    float dot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) dot += qh[d] * kh[d];
                    scores[idx] = dot * scale;
                    if (scores[idx] > max_s) max_s = scores[idx];
                }
                float sum_e = 0.0f;
                for (size_t idx = 0; idx < valid_slots.size(); ++idx) {
                    scores[idx] = std::exp(scores[idx] - max_s);
                    sum_e += scores[idx];
                }
                float* oh = attn_out.data() + head * HEAD_DIM;
                for (size_t idx = 0; idx < valid_slots.size(); ++idx) {
                    float prob = scores[idx] / sum_e;
                    const float* vh = cv[li].data() + static_cast<size_t>(valid_slots[idx]) * KV_DIM + kv_h * HEAD_DIM;
                    for (int d = 0; d < HEAD_DIM; ++d) oh[d] += prob * vh[d];
                }
            }

            matvec_draft_nf4(df, lp + "self_attn.o_proj.weight", attn_out.data(), HIDDEN, Q_DIM, o_out.data());
            for (int c = 0; c < HIDDEN; ++c) x[c] += o_out[c];

            rmsnorm_bf16(x.data(), post_ln, HIDDEN, h.data());
            matvec_draft_nf4(df, lp + "mlp.gate_proj.weight", h.data(), DRAFT_INTER, HIDDEN, gate.data());
            matvec_draft_nf4(df, lp + "mlp.up_proj.weight", h.data(), DRAFT_INTER, HIDDEN, up.data());
            for (int i = 0; i < DRAFT_INTER; ++i) gate[i] = silu(gate[i]) * up[i];
            matvec_draft_nf4(df, lp + "mlp.down_proj.weight", gate.data(), HIDDEN, DRAFT_INTER, d_out.data());
            for (int c = 0; c < HIDDEN; ++c) x[c] += d_out[c];
        }

        a_prev = x;
        const uint16_t* norm_w = reinterpret_cast<const uint16_t*>(df.ptr(df.find("norm.weight")));
        rmsnorm_bf16(x.data(), norm_w, HIDDEN, out_hidden);
    }

    int step(const fermion::WeightsFile& wf, const fermion::DraftFile& df, const uint16_t* emb_norm, int tok, int pos, int step_idx) {
        std::vector<float> tmp(HIDDEN);
        step_hidden(wf, df, emb_norm, tok, pos, step_idx, tmp.data());
        return sample_argmax_head(wf, tmp.data());
    }

    int draft_k(const fermion::WeightsFile& wf, const fermion::DraftFile& df, const uint16_t* emb_norm, int anchor_tok, int anchor_pos, int k, int eos_id, std::vector<int>& out_toks) {
        out_toks.clear();
        int tok = anchor_tok;
        for (int s = 0; s < k && s < DRAFT_MAX_STEPS; ++s) {
            int nxt = step(wf, df, emb_norm, tok, anchor_pos + s, s);
            out_toks.push_back(nxt);
            tok = nxt;
            if (nxt == eos_id) break;
        }
        return static_cast<int>(out_toks.size());
    }
};

struct PassSpec {
    int li;
    int cache_pass;
};

struct CpuEngine {
    std::vector<MoeLayerIndex> moe_idx;
    CpuCodebooks cbs;
    CpuR3Cache r3_cache;
    ExpertCache exp_cache;
    CpuHeadAccel head_accel;
    CpuState st;
    DraftState draft;
    std::vector<PassSpec> passes;
    const uint16_t* emb_norm = nullptr;
    const uint16_t* final_norm = nullptr;
    const float* final_q = nullptr;
    bool use_draft = false;

    void init(const fermion::WeightsFile& wf, const fermion::DraftFile* df, int max_seq, int kv_mode = 0, int cpu_cache_mb = 1024) {
        moe_idx.resize(N_LAYERS);
        for (int li = 0; li < N_LAYERS; ++li) build_moe_index(wf, li, moe_idx[li]);
        cbs.init(wf);
        r3_cache.init();
        exp_cache.init(cpu_cache_mb);
        head_accel.reset();
        passes.clear();
        for (int i = 0; i < 6; ++i) passes.push_back({i, i});
        for (int i = 6; i < 18; ++i) passes.push_back({i, i});
        for (int i = 6; i < 18; ++i) passes.push_back({i, 24 + (i - 6)});
        for (int i = 6; i < 18; ++i) passes.push_back({i, 36 + (i - 6)});
        for (int i = 18; i < 24; ++i) passes.push_back({i, i});

        st.init(max_seq, kv_mode);
        use_draft = (df != nullptr);
        if (use_draft) draft.init();

        emb_norm = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", "embed_tokens.embed_norm.weight")));
        final_norm = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", "norm.weight")));
        final_q = reinterpret_cast<const float*>(wf.ptr(wf.find("side", "final_input.query")));
    }

    void reset() {
        st.reset();
        if (use_draft) draft.reset();
    }

    int sample_argmax_head(const fermion::WeightsFile& wf, const float* h_final_in) {
        return n2_cpu::sample_argmax_head(wf, h_final_in, &cbs, &head_accel, &r3_cache);
    }

    void sample_argmax_head_batch(const fermion::WeightsFile& wf, const float* h_finals, int n_vecs, int* best_ids) {
        n2_cpu::sample_argmax_head_batch(wf, h_finals, n_vecs, best_ids, &cbs, &head_accel, &r3_cache);
    }

    void compute_logits_batch(const fermion::WeightsFile& wf, const float* h_finals, int n_vecs, float* out_logits) const {
        n2_cpu::compute_logits_batch(wf, h_finals, n_vecs, out_logits, &cbs, &r3_cache);
    }

    void forward_batch(
        const fermion::WeightsFile& wf,
        const int* tids,
        int pos0,
        int B,
        bool need_final,
        float* h_finals_BxH,
        float* taps_Bx4xH,
        std::vector<ConvSnapshot>* out_snaps
    ) {
        std::vector<float> hb(static_cast<size_t>(B) * HIDDEN), h_L05(static_cast<size_t>(B) * HIDDEN);
        std::vector<float> prev_loop_out(static_cast<size_t>(B) * HIDDEN), h_fin_in(static_cast<size_t>(B) * HIDDEN);
        for (int t = 0; t < B; ++t) {
            float* ht = hb.data() + static_cast<size_t>(t) * HIDDEN;
            fermion::vocab_decode_row(wf.embed_idx, tids[t], wf.vocab_cb.data(), ht);
            if (tids[t] < wf.embed_idx.meta.vb_start) CpuR3Cache::apply(ht, r3_cache.embed, true);
            rmsnorm_bf16(ht, emb_norm, HIDDEN, ht);
        }
        std::vector<std::vector<float>> blocks;
        bool has_prev_loop = false;
        for (int p = 0; p < static_cast<int>(passes.size()); ++p) {
            int li = passes[p].li;
            int cache_pass = passes[p].cache_pass;
            if (p == 18 || p == 30) {
                prev_loop_out = hb;
                has_prev_loop = true;
                hb = h_L05;
            }
            if (p == 42) has_prev_loop = false;
            run_layer_pass_batch(wf, moe_idx, st, cache_pass, li, pos0, B, blocks, has_prev_loop ? prev_loop_out.data() : nullptr, hb.data(), out_snaps,
                cbs.exp_cb_u32.empty() ? nullptr : cbs.exp_cb_u32.data(), &exp_cache, &r3_cache);
            if (li == 5) h_L05 = hb;
            if (taps_Bx4xH) {
                int tap_idx = (p == 17) ? 0 : (p == 29 ? 1 : (p == 41 ? 2 : -1));
                if (tap_idx >= 0) {
                    for (int t = 0; t < B; ++t) {
                        std::memcpy(taps_Bx4xH + (static_cast<size_t>(t) * 4 + tap_idx) * HIDDEN, hb.data() + static_cast<size_t>(t) * HIDDEN, HIDDEN * sizeof(float));
                    }
                }
            }
        }
        if (!need_final && !taps_Bx4xH) return;
        block_attn_res_batch(blocks, hb.data(), B, final_q, h_fin_in.data());
        for (int t = 0; t < B; ++t) {
            float* hf = h_finals_BxH + static_cast<size_t>(t) * HIDDEN;
            rmsnorm_bf16(h_fin_in.data() + static_cast<size_t>(t) * HIDDEN, final_norm, HIDDEN, hf);
            if (taps_Bx4xH) std::memcpy(taps_Bx4xH + (static_cast<size_t>(t) * 4 + 3) * HIDDEN, hf, HIDDEN * sizeof(float));
        }
    }
};

} // namespace n2_cpu
