#pragma once

// Embedded CUDA kernels for Neutrino-2 (FERMV510 + FERMSPC1), compiled at runtime via NVRTC.
// Zero external CUDA header dependencies; compatible with sm_61+ through sm_120+.

static const char* NEUTRINO2_CUDA_SRC = R"CU(
#ifndef N2_HIDDEN
#define N2_HIDDEN 2304
#endif
#ifndef N2_INTER_DIM
#define N2_INTER_DIM 1152
#endif
#ifndef N2_N_EXPERTS
#define N2_N_EXPERTS 128
#endif
#ifndef N2_TOP_K
#define N2_TOP_K 8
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
#ifndef N2_SLIDING_WINDOW
#define N2_SLIDING_WINDOW 1024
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
#ifndef N2_SLIDING_MASK
#define N2_SLIDING_MASK (N2_SLIDING_WINDOW - 1)
#endif
#ifndef N2_RPB_RANK
#define N2_RPB_RANK 16
#endif
#ifndef N2_INV_SQRT_HD
#if N2_HEAD_DIM == 128
#define N2_INV_SQRT_HD 0.08838834764831845f
#else
#define N2_INV_SQRT_HD (1.0f / sqrtf((float)(N2_HEAD_DIM)))
#endif
#endif
#ifndef N2_HYB_LUT_U32
#define N2_HYB_LUT_U32 1024
#endif

__constant__ float NF3_C[8] = {
    -2.15194559f, -1.34390926f, -0.75600529f, -0.24509420f,
     0.24509420f,  0.75600529f,  1.34390926f,  2.15194559f
};
__constant__ float NF4_C[16] = {
    -2.73258948f, -2.06901717f, -1.61804640f, -1.25623119f,
    -0.94234049f, -0.65675908f, -0.38804829f, -0.12839501f,
     0.12839501f,  0.38804829f,  0.65675908f,  0.94234049f,
     1.25623119f,  1.61804640f,  2.06901717f,  2.73258948f
};
__constant__ float NF5_C[32] = {
    -3.26175833f, -2.69228292f, -2.31898665f, -2.03002453f,
    -1.78854859f, -1.57753539f, -1.38761365f, -1.21301925f,
    -1.04991639f, -0.89559478f, -0.74804252f, -0.60570031f,
    -0.46731150f, -0.33182400f, -0.19832270f, -0.06598050f,
     0.06598050f,  0.19832270f,  0.33182400f,  0.46731150f,
     0.60570031f,  0.74804252f,  0.89559478f,  1.04991639f,
     1.21301925f,  1.38761365f,  1.57753539f,  1.78854859f,
     2.03002453f,  2.31898665f,  2.69228292f,  3.26175833f
};

__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ unsigned short f32_to_fp16(float f) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}

__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float s[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) s[wid] = v;
    __syncthreads();
    v = (threadIdx.x < nw) ? s[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) s[0] = v;
    __syncthreads();
    float res = s[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ unsigned short trellis_state_step(const unsigned char* packed, int r, int t) {
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    int bit = t * r + (total_bits - (16 - r));
    int bo = bit >> 3;
    if (bo >= nbytes) bo -= nbytes;
    int b1 = bo + 1; if (b1 >= nbytes) b1 -= nbytes;
    int b2 = b1 + 1; if (b2 >= nbytes) b2 -= nbytes;
    int sh = bit & 7;
    unsigned int w = ((unsigned int)packed[bo] << 16) | ((unsigned int)packed[b1] << 8) | (unsigned int)packed[b2];
    return (unsigned short)((w >> (8 - sh)) & 0xFFFFu);
}

__device__ __forceinline__ unsigned short trellis_state_sh(const unsigned char* packed, int r, int nbytes, int t) {
    int total_bits = nbytes * 8;
    int bit = t * r + (total_bits - (16 - r));
    int bo = bit >> 3;
    if (bo >= nbytes) bo -= nbytes;
    int sh = bit & 7;
    unsigned int w = ((unsigned int)packed[bo] << 16) | ((unsigned int)packed[bo + 1] << 8) | (unsigned int)packed[bo + 2];
    return (unsigned short)((w >> (8 - sh)) & 0xFFFFu);
}

__device__ __forceinline__ unsigned short mix16_bijective(unsigned short x) {
    x = (unsigned short)((x ^ (x >> 8)) * 0x88b5u);
    x = (unsigned short)((x ^ (x >> 7)) * 0xdb2du);
    return (unsigned short)(x ^ (x >> 9));
}

__device__ __forceinline__ float4 decode_hyb_lut4(const unsigned int* s_lut_u32, unsigned short state) {
    unsigned short m = mix16_bijective(state);
    unsigned int pack = s_lut_u32[m & 1023u];
    int sh = ((m >> 14) & 3) << 3;
    unsigned int rot = sh ? ((pack >> sh) | (pack << (32 - sh))) : pack;
    float v0 = (float)((signed char)(rot & 255u));
    float v1 = (float)((signed char)((rot >> 8) & 255u));
    float v2 = (float)((signed char)((rot >> 16) & 255u));
    float v3 = (float)((signed char)(rot >> 24));
    int signs = (m >> 10) & 15;
    if (signs & 1) v0 = -v0;
    if (signs & 2) v1 = -v1;
    if (signs & 4) v2 = -v2;
    if (signs & 8) v3 = -v3;
    return make_float4(v0, v1, v2, v3);
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ int pack4_i8(float4 v, float inv_s) {
    int i0 = max(-127, min(127, __float2int_rn(v.x * inv_s)));
    int i1 = max(-127, min(127, __float2int_rn(v.y * inv_s)));
    int i2 = max(-127, min(127, __float2int_rn(v.z * inv_s)));
    int i3 = max(-127, min(127, __float2int_rn(v.w * inv_s)));
    return (i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24);
}

__device__ __forceinline__ int decode_hyb_i8(
    const unsigned int* s_lut_u32, unsigned short state
) {
    unsigned short m = mix16_bijective(state);
    unsigned int pack = s_lut_u32[m & 1023u];
    int sh = ((m >> 14) & 3) << 3;
    unsigned int rot = sh ? ((pack >> sh) | (pack << (32 - sh))) : pack;
    unsigned int s = (m >> 10) & 15u;
    unsigned int nm = ((s & 1u) | ((s & 2u) << 7) | ((s & 4u) << 14) | ((s & 8u) << 21)) * 0xFFu;
    unsigned int nz = ((((rot & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | rot) >> 7) & 0x01010101u;
    unsigned int eff_nm = nm & (nz * 0xFFu);
    return (int)((rot ^ eff_nm) + (eff_nm & 0x01010101u));
}

__device__ __forceinline__ float block_max_abs(float v) {
    __shared__ float s[16];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    if (lane == 0) s[wid] = v;
    __syncthreads();
    v = (threadIdx.x < nw) ? s[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_max(v);
    if (threadIdx.x == 0) s[0] = v;
    __syncthreads();
    float res = s[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ unsigned int trellis_load_be(const unsigned char* __restrict__ packed, int nbytes, int wi) {
    int b = wi << 2;
    if (b >= nbytes + 4) return 0u;
    int i0 = (b + 0 < nbytes) ? (b + 0) : (b + 0 - nbytes);
    int i1 = (b + 1 < nbytes) ? (b + 1) : (b + 1 - nbytes);
    int i2 = (b + 2 < nbytes) ? (b + 2) : (b + 2 - nbytes);
    int i3 = (b + 3 < nbytes) ? (b + 3) : (b + 3 - nbytes);
    return ((unsigned int)packed[i0] << 24) | ((unsigned int)packed[i1] << 16) |
           ((unsigned int)packed[i2] << 8) | (unsigned int)packed[i3];
}

__device__ __forceinline__ void trellis_load_warp(
    const unsigned char* __restrict__ packed, int nbytes, int lane,
    unsigned int& w0, unsigned int& w1
) {
    w0 = trellis_load_be(packed, nbytes, lane);
    w1 = (nbytes > 124 && lane < 8) ? trellis_load_be(packed, nbytes, 32 + lane) : 0u;
}

__device__ __forceinline__ unsigned short trellis_state_warp(
    unsigned int w0, unsigned int w1, int r, int total_bits, int t
) {
    int bit = t * r - (16 - r);
    if (bit < 0) bit += total_bits;
    int wi = bit >> 5;
    int wi1 = wi + 1;
    unsigned int lo0 = __shfl_sync(0xFFFFFFFFu, w0, wi & 31);
    unsigned int lo1 = __shfl_sync(0xFFFFFFFFu, w1, wi & 31);
    unsigned int lo = (wi < 32) ? lo0 : lo1;
    unsigned int hi0 = __shfl_sync(0xFFFFFFFFu, w0, wi1 & 31);
    unsigned int hi1 = __shfl_sync(0xFFFFFFFFu, w1, wi1 & 31);
    unsigned int hi = (wi1 < 32) ? hi0 : hi1;
    return (unsigned short)(__funnelshift_l(hi, lo, bit & 31) >> 16);
}

struct BlockPtrs {
    unsigned long long p[10];
};

extern "C" __global__ void k_rmsnorm_bf16(
    const float* x, const unsigned short* w_bf16, float* out, int n, int no_gamma
) {
    int t = blockIdx.x;
    const float* xt = x + t * n;
    float* ot = out + t * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = block_sum_256(ss);
    float inv = rsqrtf(ss / (float)n + 1e-6f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float g = (no_gamma || !w_bf16) ? 1.0f : bf16_to_f32(w_bf16[i]);
        ot[i] = xt[i] * inv * g;
    }
}

extern "C" __global__ void k_rmsnorm_bf16_3(
    const float* x0, const float* x1, const float* x2,
    const unsigned short* w0, const unsigned short* w1, const unsigned short* w2,
    float* o0, float* o1, float* o2, int n, int B
) {
    int idx = blockIdx.x;
    int which = idx / B;
    int t = idx - which * B;
    const float* xt = ((which == 0) ? x0 : ((which == 1) ? x1 : x2)) + t * n;
    const unsigned short* wb = (which == 0) ? w0 : ((which == 1) ? w1 : w2);
    float* ot = ((which == 0) ? o0 : ((which == 1) ? o1 : o2)) + t * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = block_sum_256(ss);
    float inv = rsqrtf(ss / (float)n + 1e-6f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float g = wb ? bf16_to_f32(wb[i]) : 1.0f;
        ot[i] = xt[i] * inv * g;
    }
}

extern "C" __global__ void k_rmsnorm_heads_bf16(
    float* x, const unsigned short* w_bf16, int n_heads, int head_dim
) {
    int t = blockIdx.y;
    int h = blockIdx.x;
    float* xh = x + (t * n_heads + h) * head_dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        ss += v * v;
    }
    __shared__ float s_inv;
    ss = block_sum_256(ss);
    if (threadIdx.x == 0) s_inv = rsqrtf(ss / (float)head_dim + 1e-6f);
    __syncthreads();
    float inv = s_inv;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float g = w_bf16 ? bf16_to_f32(w_bf16[i]) : 1.0f;
        xh[i] = xh[i] * inv * g;
    }
}

__device__ __forceinline__ void r3_run_vec(
    const float* __restrict__ x_src, float* __restrict__ x_dst,
    const float* __restrict__ signs, const float* __restrict__ Q,
    int cols, int block_size, int inv
) {
    __shared__ float xs[N2_Q_DIM];
    __shared__ float ys[N2_Q_DIM];
    int k = cols / block_size;
    int tid = threadIdx.x;

    // Fast barrier-free warp-shuffle FWHT when blockDim.x == 288 and block_size == 256 or 128 (k == 9)
    if (blockDim.x == 288 && k == 9 && (block_size == 256 || block_size == 128)) {
        int wid = tid >> 5;
        int lane = tid & 31;
        if (!inv) {
            if (block_size == 256) {
                float v[8];
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int idx = wid * 256 + m * 32 + lane;
                    v[m] = x_src[idx] * signs[idx];
                }
                #pragma unroll
                for (int s = 1; s < 32; s <<= 1) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        float u = __shfl_xor_sync(0xFFFFFFFFu, v[m], s);
                        v[m] = (lane & s) ? (u - v[m]) : (v[m] + u);
                    }
                }
                for (int p = 0; p < 8; p += 2) { float a = v[p], b = v[p+1]; v[p] = a+b; v[p+1] = a-b; }
                for (int p = 0; p < 8; p += 4) {
                    float a0 = v[p], b0 = v[p+2]; v[p] = a0+b0; v[p+2] = a0-b0;
                    float a1 = v[p+1], b1 = v[p+3]; v[p+1] = a1+b1; v[p+3] = a1-b1;
                }
                for (int p = 0; p < 4; ++p) { float a = v[p], b = v[p+4]; v[p] = a+b; v[p+4] = a-b; }
                float inv_sq = 0.0625f;
                if (Q) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) xs[wid * 256 + m * 32 + lane] = v[m] * inv_sq;
                    __syncthreads();
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        int j = m * 32 + lane;
                        float acc = 0.0f;
                        #pragma unroll
                        for (int qm = 0; qm < 9; ++qm) acc += Q[wid * 9 + qm] * xs[qm * 256 + j];
                        x_dst[wid * 256 + j] = acc;
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) x_dst[wid * 256 + m * 32 + lane] = v[m] * inv_sq;
                }
            } else { // block_size == 128
                float v[4];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int idx = wid * 128 + m * 32 + lane;
                    v[m] = x_src[idx] * signs[idx];
                }
                #pragma unroll
                for (int s = 1; s < 32; s <<= 1) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        float u = __shfl_xor_sync(0xFFFFFFFFu, v[m], s);
                        v[m] = (lane & s) ? (u - v[m]) : (v[m] + u);
                    }
                }
                { float a = v[0], b = v[1]; v[0] = a+b; v[1] = a-b; }
                { float a = v[2], b = v[3]; v[2] = a+b; v[3] = a-b; }
                { float a = v[0], b = v[2]; v[0] = a+b; v[2] = a-b; }
                { float a = v[1], b = v[3]; v[1] = a+b; v[3] = a-b; }
                float inv_sq = N2_INV_SQRT_HD;
                if (Q) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) xs[wid * 128 + m * 32 + lane] = v[m] * inv_sq;
                    __syncthreads();
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        int j = m * 32 + lane;
                        float acc = 0.0f;
                        #pragma unroll
                        for (int qm = 0; qm < 9; ++qm) acc += Q[wid * 9 + qm] * xs[qm * 128 + j];
                        x_dst[wid * 128 + j] = acc;
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) x_dst[wid * 128 + m * 32 + lane] = v[m] * inv_sq;
                }
            }
            return;
        }
    }

    // Fast Radix-4 + warp-shuffle FWHT when blockDim.x == 384, k == 3, block_size == 1024 (o_in)
    if (blockDim.x == 384 && !inv && k == 3 && block_size == 1024) {
        int wid = tid >> 5;
        int lane = tid & 31;
        int blk = wid >> 2; // 0..2
        int q = wid & 3;    // 0..3
        int q_base = blk * 1024 + q * 256;
        float v[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx = q_base + m * 32 + lane;
            v[m] = x_src[idx] * signs[idx];
        }
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                float u = __shfl_xor_sync(0xFFFFFFFFu, v[m], s);
                v[m] = (lane & s) ? (u - v[m]) : (v[m] + u);
            }
        }
        for (int p = 0; p < 8; p += 2) { float a = v[p], b = v[p+1]; v[p] = a+b; v[p+1] = a-b; }
        for (int p = 0; p < 8; p += 4) {
            float a0 = v[p], b0 = v[p+2]; v[p] = a0+b0; v[p+2] = a0-b0;
            float a1 = v[p+1], b1 = v[p+3]; v[p+1] = a1+b1; v[p+3] = a1-b1;
        }
        for (int p = 0; p < 4; ++p) { float a = v[p], b = v[p+4]; v[p] = a+b; v[p+4] = a-b; }
        #pragma unroll
        for (int m = 0; m < 8; ++m) xs[q_base + m * 32 + lane] = v[m];
        __syncthreads();

        const float inv_sq = 0.03125f; // 1 / sqrt(1024)
        int blk_base = blk * 1024;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int j = m * 32 + lane;
            float a = xs[blk_base + j];
            float b = xs[blk_base + 256 + j];
            float c = xs[blk_base + 512 + j];
            float d = xs[blk_base + 768 + j];
            float ab = (q & 1) ? (a - b) : (a + b);
            float cd = (q & 1) ? (c - d) : (c + d);
            float out_v = ((q & 2) ? (ab - cd) : (ab + cd)) * inv_sq;
            if (Q) ys[q_base + j] = out_v;
            else x_dst[q_base + j] = out_v;
        }
        if (Q) {
            __syncthreads();
            int off_q = q * 256;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int j = m * 32 + lane;
                int oj = off_q + j;
                float acc = Q[blk * 3 + 0] * ys[oj] + Q[blk * 3 + 1] * ys[1024 + oj] + Q[blk * 3 + 2] * ys[2048 + oj];
                x_dst[q_base + j] = acc;
            }
        }
        return;
    }

    for (int i = tid; i < cols; i += blockDim.x) xs[i] = x_src[i];
    __syncthreads();

    if (!inv) {
        for (int i = tid; i < cols; i += blockDim.x) xs[i] *= signs[i];
        __syncthreads();
    } else if (k > 1 && Q) {
        for (int i = tid; i < cols; i += blockDim.x) {
            int r = i / block_size;
            int j = i - r * block_size;
            float acc = 0.0f;
            for (int m = 0; m < k; ++m) acc += Q[m * k + r] * xs[m * block_size + j];
            ys[i] = acc;
        }
        __syncthreads();
        for (int i = tid; i < cols; i += blockDim.x) xs[i] = ys[i];
        __syncthreads();
    }

    int half_b = block_size >> 1;
    int total_pairs = cols >> 1;
    for (int len = 1; len < block_size; len <<= 1) {
        for (int p = tid; p < total_pairs; p += blockDim.x) {
            int blk = p / half_b;
            int rem = p - blk * half_b;
            int grp = rem / len;
            int j = rem - grp * len;
            int idx = blk * block_size + grp * (len << 1) + j;
            float u = xs[idx];
            float v = xs[idx + len];
            xs[idx] = u + v;
            xs[idx + len] = u - v;
        }
        __syncthreads();
    }
    float inv_sq = rsqrtf((float)block_size);
    for (int i = tid; i < cols; i += blockDim.x) xs[i] *= inv_sq;
    __syncthreads();

    if (!inv && k > 1 && Q) {
        for (int i = tid; i < cols; i += blockDim.x) {
            int r = i / block_size;
            int j = i - r * block_size;
            float acc = 0.0f;
            for (int m = 0; m < k; ++m) acc += Q[r * k + m] * xs[m * block_size + j];
            x_dst[i] = acc;
        }
    } else if (inv) {
        for (int i = tid; i < cols; i += blockDim.x) x_dst[i] = xs[i] * signs[i];
    } else {
        for (int i = tid; i < cols; i += blockDim.x) x_dst[i] = xs[i];
    }
}

extern "C" __global__ void k_r3_apply(
    const float* __restrict__ in_x, float* __restrict__ out_x,
    const float* __restrict__ signs, const float* __restrict__ Q,
    int cols, int block_size, int inv, int strided_n
) {
    int t = blockIdx.x;
    r3_run_vec(in_x + t * cols, out_x + t * cols, signs, Q, cols, block_size, inv);
}

extern "C" __global__ void k_r3_apply3(
    const float* __restrict__ in0, const float* __restrict__ in1, const float* __restrict__ in2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    const float* __restrict__ signs, const float* __restrict__ Q,
    int cols, int block_size, int B
) {
    int idx = blockIdx.x;
    int which = idx / B;
    int t = idx - which * B;
    const float* src = (which == 0) ? (in0 + t * cols) : ((which == 1) ? (in1 + t * cols) : (in2 + t * cols));
    float* dst = (which == 0) ? (out0 + t * cols) : ((which == 1) ? (out1 + t * cols) : (out2 + t * cols));
    r3_run_vec(src, dst, signs, Q, cols, block_size, 0);
}

extern "C" __global__ void k_r3_apply_q8(
    const float* __restrict__ in_x, float* __restrict__ tmp_f32,
    int* __restrict__ out_q8, float* __restrict__ out_sc,
    const float* __restrict__ signs, const float* __restrict__ Q,
    int cols, int block_size
) {
    int t = blockIdx.x;
    float* dst_f = tmp_f32 + t * cols;
    r3_run_vec(in_x + t * cols, dst_f, signs, Q, cols, block_size, 0);
    __syncthreads();
    int n4 = cols >> 2;
    const float4* src4 = (const float4*)dst_f;
    float ma = 0.0f;
    for (int c = threadIdx.x; c < n4; c += blockDim.x) {
        float4 v = src4[c];
        ma = fmaxf(ma, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    ma = block_max_abs(ma);
    float sc = (ma > 1e-12f) ? (ma * (1.0f / 127.0f)) : 1.0f;
    float inv_s = (ma > 1e-12f) ? (127.0f / ma) : 0.0f;
    if (threadIdx.x == 0) out_sc[t] = sc;
    int* dq = out_q8 + t * n4;
    for (int c = threadIdx.x; c < n4; c += blockDim.x) {
        dq[c] = pack4_i8(src4[c], inv_s);
    }
}

extern "C" __global__ void k_block_attn_res(
    BlockPtrs bp, int nb, const float* cur, const float* query_f32, float* out, int cols
) {
    int t = blockIdx.x;
    if (!query_f32) {
        const float* ct = cur + t * cols;
        float* ot = out + t * cols;
        for (int c = threadIdx.x; c < cols; c += 256) ot[c] = ct[c];
        return;
    }
    __shared__ float s_inv[10];
    __shared__ float s_w[10];
    for (int i = 0; i <= nb; ++i) {
        const float* src = (i < nb) ? ((const float*)bp.p[i] + t * cols) : (cur + t * cols);
        float ss = 0.0f;
        for (int c = threadIdx.x; c < cols; c += 256) {
            float v = src[c];
            ss += v * v;
        }
        ss = block_sum_256(ss);
        float inv = rsqrtf(ss / (float)cols + 1e-6f);
        float dot = 0.0f;
        for (int c = threadIdx.x; c < cols; c += 256) {
            dot += (src[c] * inv) * query_f32[c];
        }
        dot = block_sum_256(dot);
        if (threadIdx.x == 0) {
            s_inv[i] = inv;
            s_w[i] = dot * rsqrtf((float)cols);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float ml = -1e30f;
        for (int i = 0; i <= nb; ++i) if (s_w[i] > ml) ml = s_w[i];
        float se = 0.0f;
        for (int i = 0; i <= nb; ++i) { s_w[i] = expf(s_w[i] - ml); se += s_w[i]; }
        for (int i = 0; i <= nb; ++i) s_w[i] /= se;
    }
    __syncthreads();
    float* ot = out + t * cols;
    for (int c = threadIdx.x; c < cols; c += 256) {
        float acc = 0.0f;
        for (int i = 0; i <= nb; ++i) {
            const float* src = (i < nb) ? ((const float*)bp.p[i] + t * cols) : (cur + t * cols);
            acc += (s_w[i] * s_inv[i]) * src[c];
        }
        ot[c] = acc;
    }
}

extern "C" __global__ void k_block_attn_res_3(
    BlockPtrs bp, int nb, const float* cur,
    const float* q0, const float* q1, const float* q2,
    float* o0, float* o1, float* o2, int cols
) {
    int t = blockIdx.x;
    __shared__ float s_inv[10], s_w0[10], s_w1[10], s_w2[10];
    float inv_sq = rsqrtf((float)cols);
    for (int i = 0; i <= nb; ++i) {
        const float* src = (i < nb) ? ((const float*)bp.p[i] + t * cols) : (cur + t * cols);
        float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (int c = threadIdx.x; c < cols; c += 256) {
            float v = src[c];
            ss += v * v;
            d0 += v * q0[c];
            d1 += v * q1[c];
            d2 += v * q2[c];
        }
        ss = block_sum_256(ss);
        float inv = rsqrtf(ss / (float)cols + 1e-6f);
        d0 = block_sum_256(d0);
        d1 = block_sum_256(d1);
        d2 = block_sum_256(d2);
        if (threadIdx.x == 0) {
            s_inv[i] = inv;
            s_w0[i] = d0 * inv * inv_sq;
            s_w1[i] = d1 * inv * inv_sq;
            s_w2[i] = d2 * inv * inv_sq;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        auto smax = [&](float* w) {
            float ml = -1e30f;
            for (int i = 0; i <= nb; ++i) if (w[i] > ml) ml = w[i];
            float se = 0.0f;
            for (int i = 0; i <= nb; ++i) { w[i] = expf(w[i] - ml); se += w[i]; }
            for (int i = 0; i <= nb; ++i) w[i] = (w[i] / se) * s_inv[i];
        };
        smax(s_w0); smax(s_w1); smax(s_w2);
    }
    __syncthreads();
    float* p0 = o0 + t * cols;
    float* p1 = o1 + t * cols;
    float* p2 = o2 + t * cols;
    for (int c = threadIdx.x; c < cols; c += 256) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int i = 0; i <= nb; ++i) {
            float v = (i < nb) ? ((const float*)bp.p[i])[t * cols + c] : cur[t * cols + c];
            a0 += s_w0[i] * v;
            a1 += s_w1[i] * v;
            a2 += s_w2[i] * v;
        }
        p0[c] = a0; p1[c] = a1; p2[c] = a2;
    }
}

extern "C" __global__ void k_msg_gate_prep_cat(const float* cur, const float* prev, float* cat, int cols) {
    int t = blockIdx.x;
    const float* ct = cur + t * cols;
    const float* pt = prev + t * cols;
    float* dst = cat + t * cols * 2;
    float sc = 0.0f, sp = 0.0f;
    for (int i = threadIdx.x; i < cols; i += 256) {
        float vc = ct[i], vp = pt[i];
        sc += vc * vc; sp += vp * vp;
    }
    sc = block_sum_256(sc);
    sp = block_sum_256(sp);
    float ic = rsqrtf(sc / (float)cols + 1e-6f);
    float ip = rsqrtf(sp / (float)cols + 1e-6f);
    for (int i = threadIdx.x; i < cols; i += 256) {
        dst[i] = ct[i] * ic;
        dst[cols + i] = pt[i] * ip;
    }
}

extern "C" __global__ void k_msg_gate_apply(const float* cur, const float* prev, const float* fg, const float* mg, float* out, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = (1.0f - tanhf(fg[i])) * cur[i] + tanhf(mg[i]) * prev[i];
}

#if __CUDA_ARCH__ >= 750
__device__ __forceinline__ unsigned int f32x2_to_f16x2(float a, float b) {
    unsigned int r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
#endif

extern "C" __global__ void k_dequant_nf_to_fp16(
    const unsigned char* __restrict__ q_ptr, const unsigned short* __restrict__ sc_ptr,
    unsigned short* __restrict__ out_f16, int rows, int cols, int bits, int gsize
) {
    int r = blockIdx.y * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= rows) return;
    int col_base = blockIdx.x * 256;
    if (bits == 4) {
        int c = col_base + lane * 8;
        if (c >= cols) return;
        const unsigned int* q32 = (const unsigned int*)(q_ptr + (unsigned long long)r * ((unsigned long long)cols >> 1));
        float sc = fp16_to_f32(sc_ptr[(unsigned long long)r * (cols / gsize) + (c / gsize)]);
        unsigned int w32 = q32[c >> 3];
        unsigned short* dst = out_f16 + (unsigned long long)r * cols + c;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = f32_to_fp16(NF4_C[(w32 >> (i * 4)) & 15u] * sc);
        }
    } else if (bits == 5) {
        int c = col_base + lane * 8;
        if (c >= cols) return;
        unsigned long long row_bytes = (unsigned long long)cols * 5ull / 8ull;
        const unsigned char* qr = q_ptr + (unsigned long long)r * row_bytes + (c * 5) / 8;
        float sc = fp16_to_f32(sc_ptr[(unsigned long long)r * (cols / gsize) + (c / gsize)]);
        unsigned short* dst = out_f16 + (unsigned long long)r * cols + c;
        unsigned long long pack = 0;
        for (int b = 0; b < 5; ++b) pack |= ((unsigned long long)qr[b]) << (b * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = f32_to_fp16(NF5_C[(pack >> (i * 5)) & 31u] * sc);
        }
    } else {
        int c = col_base + lane * 8;
        if (c >= cols) return;
        unsigned long long row_bytes = (unsigned long long)cols * 3ull / 8ull;
        const unsigned char* qr = q_ptr + (unsigned long long)r * row_bytes + (c * 3) / 8;
        float sc = fp16_to_f32(sc_ptr[(unsigned long long)r * (cols / gsize) + (c / gsize)]);
        unsigned short* dst = out_f16 + (unsigned long long)r * cols + c;
        unsigned int pack = (unsigned int)qr[0] | ((unsigned int)qr[1] << 8) | ((unsigned int)qr[2] << 16);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = f32_to_fp16(NF3_C[(pack >> (i * 3)) & 7u] * sc);
        }
    }
}

extern "C" __global__ void k_dequant_q8_to_fp16(
    const unsigned char* __restrict__ raw_ptr, unsigned short* __restrict__ out_f16, int rows, int cols
) {
    int r = blockIdx.y * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= rows) return;
    int c = blockIdx.x * 128 + lane * 4;
    if (c >= cols) return;
    const unsigned int* q32 = (const unsigned int*)(raw_ptr + (unsigned long long)r * cols);
    const unsigned short* sc_row = (const unsigned short*)(raw_ptr + (unsigned long long)rows * cols) + (unsigned long long)r * (cols >> 6);
    float sc = fp16_to_f32(sc_row[c >> 6]);
    unsigned int u4 = q32[c >> 2];
    unsigned short* dst = out_f16 + (unsigned long long)r * cols + c;
    dst[0] = f32_to_fp16((float)((int)(u4 & 255u) - 127) * sc);
    dst[1] = f32_to_fp16((float)((int)((u4 >> 8) & 255u) - 127) * sc);
    dst[2] = f32_to_fp16((float)((int)((u4 >> 16) & 255u) - 127) * sc);
    dst[3] = f32_to_fp16((float)((int)(u4 >> 24) - 127) * sc);
}

extern "C" __global__ void k_gemm_fp16_mma(
    const unsigned short* __restrict__ W_f16, const float* __restrict__ X,
    float* __restrict__ out, int rows, int cols, int B
) {
#if __CUDA_ARCH__ >= 750
    // grid: ((rows + 63)/64, (B + 63)/64), block: 128 (4 warps: 2x2 of 32x32)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = wid >> 1;
    int wn = wid & 1;
    int m0 = blockIdx.x * 64;
    int n0 = blockIdx.y * 64;
    if (m0 >= rows || n0 >= B) return;

    __shared__ unsigned int sA[64][20]; // 64 rows x 40 halves (32 + 8 pad)
    __shared__ unsigned int sB[64][20]; // 64 tokens x 40 halves

    float acc[2][4][4] = {};
    int gid = lane >> 2;
    int tid = lane & 3;

    for (int k0 = 0; k0 < cols; k0 += 32) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 128 + threadIdx.x;
            int rm = idx >> 4;
            int rk2 = idx & 15;
            int gm = m0 + rm;
            int gk = k0 + rk2 * 2;
            sA[rm][rk2] = (gm < rows && gk < cols) ? *((const unsigned int*)(W_f16 + (unsigned long long)gm * cols + gk)) : 0u;
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 128 + threadIdx.x;
            int rn = idx >> 4;
            int rk2 = idx & 15;
            int gn = n0 + rn;
            int gk = k0 + rk2 * 2;
            if (gn < B && gk < cols) {
                const float2 xv = *((const float2*)(X + (unsigned long long)gn * cols + gk));
                sB[rn][rk2] = f32x2_to_f16x2(xv.x, xv.y);
            } else {
                sB[rn][rk2] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k2 = kk * 8;
            unsigned int a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm * 32 + mi * 16 + gid;
                a_frag[mi][0] = sA[r0][k2 + tid];
                a_frag[mi][1] = sA[r0 + 8][k2 + tid];
                a_frag[mi][2] = sA[r0][k2 + tid + 4];
                a_frag[mi][3] = sA[r0 + 8][k2 + tid + 4];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c0 = wn * 32 + ni * 8 + gid;
                unsigned int b0 = sB[c0][k2 + tid];
                unsigned int b1 = sB[c0][k2 + tid + 4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm * 32 + mi * 16 + gid;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = n0 + wn * 32 + ni * 8 + tid * 2;
            int c1 = c0 + 1;
            if (c0 < B) {
                if (r0 < rows) out[(unsigned long long)c0 * rows + r0] = acc[mi][ni][0];
                if (r1 < rows) out[(unsigned long long)c0 * rows + r1] = acc[mi][ni][2];
            }
            if (c1 < B) {
                if (r0 < rows) out[(unsigned long long)c1 * rows + r0] = acc[mi][ni][1];
                if (r1 < rows) out[(unsigned long long)c1 * rows + r1] = acc[mi][ni][3];
            }
        }
    }
#endif
}

extern "C" __global__ void k_gemm_nf4_t32(
    const unsigned char* __restrict__ q_ptr, const unsigned short* __restrict__ sc_ptr,
    const float* __restrict__ X, float* __restrict__ out, int rows, int cols, int B
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + wid;
    int t0 = blockIdx.y * 32;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 32) t_cnt = 32;

    __shared__ float snf4[16][32];
    __shared__ float sx[32][256];
    for (int i = threadIdx.x; i < 512; i += 256) snf4[i >> 5][i & 31] = NF4_C[i >> 5];

    const unsigned int* __restrict__ q32 = (const unsigned int*)(q_ptr + (unsigned long long)r * ((unsigned long long)cols >> 1));
    const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r * (cols >> 7);
    int n_steps = cols >> 8;
    float acc[32] = {};

    for (int p = 0; p < n_steps; ++p) {
        int c_off = p * 256;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 256 + threadIdx.x;
            int k = idx >> 6;
            int c4 = (idx & 63) << 2;
            if (k < t_cnt) {
                *reinterpret_cast<float4*>(&sx[k][c4]) = *reinterpret_cast<const float4*>(X + (t0 + k) * cols + c_off + c4);
            }
        }
        __syncthreads();
        if (r < rows) {
            float sc = fp16_to_f32(sc_row[p * 2 + (lane >> 4)]);
            unsigned int w32 = q32[p * 32 + lane];
            float w0 = snf4[w32 & 15u][lane] * sc;
            float w1 = snf4[(w32 >> 4) & 15u][lane] * sc;
            float w2 = snf4[(w32 >> 8) & 15u][lane] * sc;
            float w3 = snf4[(w32 >> 12) & 15u][lane] * sc;
            float w4 = snf4[(w32 >> 16) & 15u][lane] * sc;
            float w5 = snf4[(w32 >> 20) & 15u][lane] * sc;
            float w6 = snf4[(w32 >> 24) & 15u][lane] * sc;
            float w7 = snf4[(w32 >> 28) & 15u][lane] * sc;
            int lc = lane * 8;
            for (int k = 0; k < t_cnt; ++k) {
                const float4 a = *reinterpret_cast<const float4*>(&sx[k][lc]);
                const float4 b = *reinterpret_cast<const float4*>(&sx[k][lc + 4]);
                acc[k] += w0*a.x + w1*a.y + w2*a.z + w3*a.w + w4*b.x + w5*b.y + w6*b.z + w7*b.w;
            }
        }
        __syncthreads();
    }
    if (r < rows) {
        for (int k = 0; k < t_cnt; ++k) {
            float s = warp_sum(acc[k]);
            if (lane == 0) out[(t0 + k) * rows + r] = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) k_gemm_nf4_rb128x64(
    const unsigned char* __restrict__ q_ptr, const unsigned short* __restrict__ sc_ptr,
    const float* __restrict__ X, float* __restrict__ out, int rows, int cols, int B
) {
    // sm_61 FP32 register-blocked NF4 GEMM: BM=128 rows, BN=64 tokens, BK=8 (double-buffered),
    // 128 threads (4 warps), 8x8 outputs/thread, 100% coalesced uint4 NF4 staging per 128-col group.
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int r0 = blockIdx.x * 128;
    const int t0 = blockIdx.y * 64;
    if (t0 >= B || r0 >= rows) return;

    __shared__ float snf4[16][32];
    __shared__ unsigned int sQ[16][128];
    __shared__ float sW[2][8][128];
    __shared__ float sX[2][8][68];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = i * 128 + tid;
        snf4[idx >> 5][idx & 31] = NF4_C[idx >> 5];
    }
    __syncthreads();

    const int rm = tid & 15;
    const int rn = tid >> 4;
    const int r_glob = r0 + tid;
    const unsigned long long cols_half = (unsigned long long)cols >> 1;
    const unsigned long long cols_grp = (unsigned long long)cols >> 7;
    const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r_glob * cols_grp;

    const int t_ld = tid >> 1;
    const int k_ld4 = (tid & 1) << 2;
    const int t_ld_g = t0 + t_ld;
    const bool t_ld_ok = (t_ld_g < B);
    const float* __restrict__ x_ld_base = X + (unsigned long long)t_ld_g * cols + k_ld4;

    const int w4 = tid & 3;
    const int row_base = tid >> 2;
    const int n_grp = cols >> 7;

    float acc[8][8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) acc[m][n] = 0.0f;
    }

    for (int g = 0; g < n_grp; ++g) {
        const unsigned long long g_byte = (unsigned long long)g * 64ull + (unsigned long long)w4 * 16ull;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int rl = s * 32 + row_base;
            int rg = r0 + rl;
            uint4 qv = (rg < rows)
                ? *reinterpret_cast<const uint4*>(q_ptr + (unsigned long long)rg * cols_half + g_byte)
                : make_uint4(0u, 0u, 0u, 0u);
            sQ[w4 * 4 + 0][rl] = qv.x;
            sQ[w4 * 4 + 1][rl] = qv.y;
            sQ[w4 * 4 + 2][rl] = qv.z;
            sQ[w4 * 4 + 3][rl] = qv.w;
        }
        float sc = (r_glob < rows) ? fp16_to_f32(sc_row[g]) : 0.0f;
        __syncthreads();

        // Preload sub=0 into buffer 0
        int c_off0 = g * 128;
        float4 xv_cur = t_ld_ok ? *reinterpret_cast<const float4*>(x_ld_base + c_off0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        unsigned int w32 = sQ[0][tid];
        sW[0][0][tid] = snf4[w32 & 15u][lane] * sc;
        sW[0][1][tid] = snf4[(w32 >> 4) & 15u][lane] * sc;
        sW[0][2][tid] = snf4[(w32 >> 8) & 15u][lane] * sc;
        sW[0][3][tid] = snf4[(w32 >> 12) & 15u][lane] * sc;
        sW[0][4][tid] = snf4[(w32 >> 16) & 15u][lane] * sc;
        sW[0][5][tid] = snf4[(w32 >> 20) & 15u][lane] * sc;
        sW[0][6][tid] = snf4[(w32 >> 24) & 15u][lane] * sc;
        sW[0][7][tid] = snf4[w32 >> 28][lane] * sc;
        sX[0][k_ld4 + 0][t_ld] = xv_cur.x;
        sX[0][k_ld4 + 1][t_ld] = xv_cur.y;
        sX[0][k_ld4 + 2][t_ld] = xv_cur.z;
        sX[0][k_ld4 + 3][t_ld] = xv_cur.w;
        __syncthreads();

        int buf = 0;
        for (int sub = 0; sub < 16; ++sub) {
            int nxt = buf ^ 1;
            float4 xv_nxt;
            unsigned int w32_nxt = 0u;
            if (sub + 1 < 16) {
                int c_nxt = c_off0 + (sub + 1) * 8;
                xv_nxt = t_ld_ok ? *reinterpret_cast<const float4*>(x_ld_base + c_nxt) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                w32_nxt = sQ[sub + 1][tid];
            }

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float4 a0 = *reinterpret_cast<const float4*>(&sW[buf][k][rm * 4]);
                float4 a1 = *reinterpret_cast<const float4*>(&sW[buf][k][64 + rm * 4]);
                float4 b0 = *reinterpret_cast<const float4*>(&sX[buf][k][rn * 4]);
                float4 b1 = *reinterpret_cast<const float4*>(&sX[buf][k][32 + rn * 4]);

                acc[0][0] = fmaf(a0.x, b0.x, acc[0][0]); acc[0][1] = fmaf(a0.x, b0.y, acc[0][1]);
                acc[0][2] = fmaf(a0.x, b0.z, acc[0][2]); acc[0][3] = fmaf(a0.x, b0.w, acc[0][3]);
                acc[0][4] = fmaf(a0.x, b1.x, acc[0][4]); acc[0][5] = fmaf(a0.x, b1.y, acc[0][5]);
                acc[0][6] = fmaf(a0.x, b1.z, acc[0][6]); acc[0][7] = fmaf(a0.x, b1.w, acc[0][7]);

                acc[1][0] = fmaf(a0.y, b0.x, acc[1][0]); acc[1][1] = fmaf(a0.y, b0.y, acc[1][1]);
                acc[1][2] = fmaf(a0.y, b0.z, acc[1][2]); acc[1][3] = fmaf(a0.y, b0.w, acc[1][3]);
                acc[1][4] = fmaf(a0.y, b1.x, acc[1][4]); acc[1][5] = fmaf(a0.y, b1.y, acc[1][5]);
                acc[1][6] = fmaf(a0.y, b1.z, acc[1][6]); acc[1][7] = fmaf(a0.y, b1.w, acc[1][7]);

                acc[2][0] = fmaf(a0.z, b0.x, acc[2][0]); acc[2][1] = fmaf(a0.z, b0.y, acc[2][1]);
                acc[2][2] = fmaf(a0.z, b0.z, acc[2][2]); acc[2][3] = fmaf(a0.z, b0.w, acc[2][3]);
                acc[2][4] = fmaf(a0.z, b1.x, acc[2][4]); acc[2][5] = fmaf(a0.z, b1.y, acc[2][5]);
                acc[2][6] = fmaf(a0.z, b1.z, acc[2][6]); acc[2][7] = fmaf(a0.z, b1.w, acc[2][7]);

                acc[3][0] = fmaf(a0.w, b0.x, acc[3][0]); acc[3][1] = fmaf(a0.w, b0.y, acc[3][1]);
                acc[3][2] = fmaf(a0.w, b0.z, acc[3][2]); acc[3][3] = fmaf(a0.w, b0.w, acc[3][3]);
                acc[3][4] = fmaf(a0.w, b1.x, acc[3][4]); acc[3][5] = fmaf(a0.w, b1.y, acc[3][5]);
                acc[3][6] = fmaf(a0.w, b1.z, acc[3][6]); acc[3][7] = fmaf(a0.w, b1.w, acc[3][7]);

                acc[4][0] = fmaf(a1.x, b0.x, acc[4][0]); acc[4][1] = fmaf(a1.x, b0.y, acc[4][1]);
                acc[4][2] = fmaf(a1.x, b0.z, acc[4][2]); acc[4][3] = fmaf(a1.x, b0.w, acc[4][3]);
                acc[4][4] = fmaf(a1.x, b1.x, acc[4][4]); acc[4][5] = fmaf(a1.x, b1.y, acc[4][5]);
                acc[4][6] = fmaf(a1.x, b1.z, acc[4][6]); acc[4][7] = fmaf(a1.x, b1.w, acc[4][7]);

                acc[5][0] = fmaf(a1.y, b0.x, acc[5][0]); acc[5][1] = fmaf(a1.y, b0.y, acc[5][1]);
                acc[5][2] = fmaf(a1.y, b0.z, acc[5][2]); acc[5][3] = fmaf(a1.y, b0.w, acc[5][3]);
                acc[5][4] = fmaf(a1.y, b1.x, acc[5][4]); acc[5][5] = fmaf(a1.y, b1.y, acc[5][5]);
                acc[5][6] = fmaf(a1.y, b1.z, acc[5][6]); acc[5][7] = fmaf(a1.y, b1.w, acc[5][7]);

                acc[6][0] = fmaf(a1.z, b0.x, acc[6][0]); acc[6][1] = fmaf(a1.z, b0.y, acc[6][1]);
                acc[6][2] = fmaf(a1.z, b0.z, acc[6][2]); acc[6][3] = fmaf(a1.z, b0.w, acc[6][3]);
                acc[6][4] = fmaf(a1.z, b1.x, acc[6][4]); acc[6][5] = fmaf(a1.z, b1.y, acc[6][5]);
                acc[6][6] = fmaf(a1.z, b1.z, acc[6][6]); acc[6][7] = fmaf(a1.z, b1.w, acc[6][7]);

                acc[7][0] = fmaf(a1.w, b0.x, acc[7][0]); acc[7][1] = fmaf(a1.w, b0.y, acc[7][1]);
                acc[7][2] = fmaf(a1.w, b0.z, acc[7][2]); acc[7][3] = fmaf(a1.w, b0.w, acc[7][3]);
                acc[7][4] = fmaf(a1.w, b1.x, acc[7][4]); acc[7][5] = fmaf(a1.w, b1.y, acc[7][5]);
                acc[7][6] = fmaf(a1.w, b1.z, acc[7][6]); acc[7][7] = fmaf(a1.w, b1.w, acc[7][7]);
            }

            if (sub + 1 < 16) {
                sW[nxt][0][tid] = snf4[w32_nxt & 15u][lane] * sc;
                sW[nxt][1][tid] = snf4[(w32_nxt >> 4) & 15u][lane] * sc;
                sW[nxt][2][tid] = snf4[(w32_nxt >> 8) & 15u][lane] * sc;
                sW[nxt][3][tid] = snf4[(w32_nxt >> 12) & 15u][lane] * sc;
                sW[nxt][4][tid] = snf4[(w32_nxt >> 16) & 15u][lane] * sc;
                sW[nxt][5][tid] = snf4[(w32_nxt >> 20) & 15u][lane] * sc;
                sW[nxt][6][tid] = snf4[(w32_nxt >> 24) & 15u][lane] * sc;
                sW[nxt][7][tid] = snf4[w32_nxt >> 28][lane] * sc;
                sX[nxt][k_ld4 + 0][t_ld] = xv_nxt.x;
                sX[nxt][k_ld4 + 1][t_ld] = xv_nxt.y;
                sX[nxt][k_ld4 + 2][t_ld] = xv_nxt.z;
                sX[nxt][k_ld4 + 3][t_ld] = xv_nxt.w;
                __syncthreads();
                buf = nxt;
            }
        }
        __syncthreads();
    }

    const int ra = r0 + rm * 4;
    const int rb = r0 + 64 + rm * 4;
    const int ta = t0 + rn * 4;
    const int tb = t0 + 32 + rn * 4;
    const bool ra_ok = (ra < rows);
    const bool rb_ok = (rb < rows);

    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        if (ta + n < B) {
            float* dst = out + (unsigned long long)(ta + n) * rows;
            if (ra_ok) *reinterpret_cast<float4*>(dst + ra) = make_float4(acc[0][n], acc[1][n], acc[2][n], acc[3][n]);
            if (rb_ok) *reinterpret_cast<float4*>(dst + rb) = make_float4(acc[4][n], acc[5][n], acc[6][n], acc[7][n]);
        }
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        if (tb + n < B) {
            float* dst = out + (unsigned long long)(tb + n) * rows;
            if (ra_ok) *reinterpret_cast<float4*>(dst + ra) = make_float4(acc[0][4 + n], acc[1][4 + n], acc[2][4 + n], acc[3][4 + n]);
            if (rb_ok) *reinterpret_cast<float4*>(dst + rb) = make_float4(acc[4][4 + n], acc[5][4 + n], acc[6][4 + n], acc[7][4 + n]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) k_gemm_nf4_rb64x64(
    const unsigned char* __restrict__ q_ptr, const unsigned short* __restrict__ sc_ptr,
    const float* __restrict__ X, float* __restrict__ out, int rows, int cols, int B
) {
    // sm_61 FP32 register-blocked NF4 GEMM for smaller-row projections (k/v/rpb):
    // BM=64 rows, BN=64 tokens, BK=8 (double-buffered), 128 threads (4 warps), 4x8 outputs/thread.
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int r0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 64;
    if (t0 >= B || r0 >= rows) return;

    __shared__ float snf4[16][32];
    __shared__ unsigned int sQ[16][64];
    __shared__ float sW[2][8][64];
    __shared__ float sX[2][8][68];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = i * 128 + tid;
        snf4[idx >> 5][idx & 31] = NF4_C[idx >> 5];
    }
    __syncthreads();

    const int rm = tid & 15; // 16 * 4 = 64 rows
    const int rn = tid >> 4; // 8 * 8 = 64 tokens
    const unsigned long long cols_half = (unsigned long long)cols >> 1;
    const unsigned long long cols_grp = (unsigned long long)cols >> 7;
    const int r_d = tid & 63;
    const int r_dg = r0 + r_d;
    const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r_dg * cols_grp;

    const int t_ld = tid >> 1;
    const int k_ld4 = (tid & 1) << 2;
    const int t_ld_g = t0 + t_ld;
    const bool t_ld_ok = (t_ld_g < B);
    const float* __restrict__ x_ld_base = X + (unsigned long long)t_ld_g * cols + k_ld4;

    const int w4 = tid & 3;
    const int row_base = tid >> 2; // 0..31
    const int n_grp = cols >> 7;

    float acc[4][8];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) acc[m][n] = 0.0f;
    }

    for (int g = 0; g < n_grp; ++g) {
        const unsigned long long g_byte = (unsigned long long)g * 64ull + (unsigned long long)w4 * 16ull;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int rl = s * 32 + row_base;
            int rg = r0 + rl;
            uint4 qv = (rg < rows)
                ? *reinterpret_cast<const uint4*>(q_ptr + (unsigned long long)rg * cols_half + g_byte)
                : make_uint4(0u, 0u, 0u, 0u);
            sQ[w4 * 4 + 0][rl] = qv.x;
            sQ[w4 * 4 + 1][rl] = qv.y;
            sQ[w4 * 4 + 2][rl] = qv.z;
            sQ[w4 * 4 + 3][rl] = qv.w;
        }
        float sc = (r_dg < rows) ? fp16_to_f32(sc_row[g]) : 0.0f;
        __syncthreads();

        int c_off0 = g * 128;
        float4 xv_cur = t_ld_ok ? *reinterpret_cast<const float4*>(x_ld_base + c_off0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < 64) {
            unsigned int w32 = sQ[0][r_d];
            sW[0][0][r_d] = snf4[w32 & 15u][lane] * sc;
            sW[0][1][r_d] = snf4[(w32 >> 4) & 15u][lane] * sc;
            sW[0][2][r_d] = snf4[(w32 >> 8) & 15u][lane] * sc;
            sW[0][3][r_d] = snf4[(w32 >> 12) & 15u][lane] * sc;
            sW[0][4][r_d] = snf4[(w32 >> 16) & 15u][lane] * sc;
            sW[0][5][r_d] = snf4[(w32 >> 20) & 15u][lane] * sc;
            sW[0][6][r_d] = snf4[(w32 >> 24) & 15u][lane] * sc;
            sW[0][7][r_d] = snf4[w32 >> 28][lane] * sc;
        }
        sX[0][k_ld4 + 0][t_ld] = xv_cur.x;
        sX[0][k_ld4 + 1][t_ld] = xv_cur.y;
        sX[0][k_ld4 + 2][t_ld] = xv_cur.z;
        sX[0][k_ld4 + 3][t_ld] = xv_cur.w;
        __syncthreads();

        int buf = 0;
        for (int sub = 0; sub < 16; ++sub) {
            int nxt = buf ^ 1;
            float4 xv_nxt;
            unsigned int w32_nxt = 0u;
            if (sub + 1 < 16) {
                int c_nxt = c_off0 + (sub + 1) * 8;
                xv_nxt = t_ld_ok ? *reinterpret_cast<const float4*>(x_ld_base + c_nxt) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (tid < 64) w32_nxt = sQ[sub + 1][r_d];
            }

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float4 a0 = *reinterpret_cast<const float4*>(&sW[buf][k][rm * 4]);
                float4 b0 = *reinterpret_cast<const float4*>(&sX[buf][k][rn * 4]);
                float4 b1 = *reinterpret_cast<const float4*>(&sX[buf][k][32 + rn * 4]);

                acc[0][0] = fmaf(a0.x, b0.x, acc[0][0]); acc[0][1] = fmaf(a0.x, b0.y, acc[0][1]);
                acc[0][2] = fmaf(a0.x, b0.z, acc[0][2]); acc[0][3] = fmaf(a0.x, b0.w, acc[0][3]);
                acc[0][4] = fmaf(a0.x, b1.x, acc[0][4]); acc[0][5] = fmaf(a0.x, b1.y, acc[0][5]);
                acc[0][6] = fmaf(a0.x, b1.z, acc[0][6]); acc[0][7] = fmaf(a0.x, b1.w, acc[0][7]);

                acc[1][0] = fmaf(a0.y, b0.x, acc[1][0]); acc[1][1] = fmaf(a0.y, b0.y, acc[1][1]);
                acc[1][2] = fmaf(a0.y, b0.z, acc[1][2]); acc[1][3] = fmaf(a0.y, b0.w, acc[1][3]);
                acc[1][4] = fmaf(a0.y, b1.x, acc[1][4]); acc[1][5] = fmaf(a0.y, b1.y, acc[1][5]);
                acc[1][6] = fmaf(a0.y, b1.z, acc[1][6]); acc[1][7] = fmaf(a0.y, b1.w, acc[1][7]);

                acc[2][0] = fmaf(a0.z, b0.x, acc[2][0]); acc[2][1] = fmaf(a0.z, b0.y, acc[2][1]);
                acc[2][2] = fmaf(a0.z, b0.z, acc[2][2]); acc[2][3] = fmaf(a0.z, b0.w, acc[2][3]);
                acc[2][4] = fmaf(a0.z, b1.x, acc[2][4]); acc[2][5] = fmaf(a0.z, b1.y, acc[2][5]);
                acc[2][6] = fmaf(a0.z, b1.z, acc[2][6]); acc[2][7] = fmaf(a0.z, b1.w, acc[2][7]);

                acc[3][0] = fmaf(a0.w, b0.x, acc[3][0]); acc[3][1] = fmaf(a0.w, b0.y, acc[3][1]);
                acc[3][2] = fmaf(a0.w, b0.z, acc[3][2]); acc[3][3] = fmaf(a0.w, b0.w, acc[3][3]);
                acc[3][4] = fmaf(a0.w, b1.x, acc[3][4]); acc[3][5] = fmaf(a0.w, b1.y, acc[3][5]);
                acc[3][6] = fmaf(a0.w, b1.z, acc[3][6]); acc[3][7] = fmaf(a0.w, b1.w, acc[3][7]);
            }

            if (sub + 1 < 16) {
                if (tid < 64) {
                    sW[nxt][0][r_d] = snf4[w32_nxt & 15u][lane] * sc;
                    sW[nxt][1][r_d] = snf4[(w32_nxt >> 4) & 15u][lane] * sc;
                    sW[nxt][2][r_d] = snf4[(w32_nxt >> 8) & 15u][lane] * sc;
                    sW[nxt][3][r_d] = snf4[(w32_nxt >> 12) & 15u][lane] * sc;
                    sW[nxt][4][r_d] = snf4[(w32_nxt >> 16) & 15u][lane] * sc;
                    sW[nxt][5][r_d] = snf4[(w32_nxt >> 20) & 15u][lane] * sc;
                    sW[nxt][6][r_d] = snf4[(w32_nxt >> 24) & 15u][lane] * sc;
                    sW[nxt][7][r_d] = snf4[w32_nxt >> 28][lane] * sc;
                }
                sX[nxt][k_ld4 + 0][t_ld] = xv_nxt.x;
                sX[nxt][k_ld4 + 1][t_ld] = xv_nxt.y;
                sX[nxt][k_ld4 + 2][t_ld] = xv_nxt.z;
                sX[nxt][k_ld4 + 3][t_ld] = xv_nxt.w;
                __syncthreads();
                buf = nxt;
            }
        }
        __syncthreads();
    }

    const int ra = r0 + rm * 4;
    const int ta = t0 + rn * 4;
    const int tb = t0 + 32 + rn * 4;
    if (ra < rows) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            if (ta + n < B) *reinterpret_cast<float4*>(out + (unsigned long long)(ta + n) * rows + ra) = make_float4(acc[0][n], acc[1][n], acc[2][n], acc[3][n]);
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            if (tb + n < B) *reinterpret_cast<float4*>(out + (unsigned long long)(tb + n) * rows + ra) = make_float4(acc[0][4 + n], acc[1][4 + n], acc[2][4 + n], acc[3][4 + n]);
        }
    }
}

extern "C" __global__ void k_matvec_nf(
    const unsigned char* __restrict__ q_ptr, const unsigned short* __restrict__ sc_ptr,
    const float* __restrict__ X, float* __restrict__ out, int rows, int cols, int B, int bits, int gsize
) {
    // 8 warps/block, 1 warp/row; grid.y handles chunks of 8 tokens for NF4/NF5 (4 for fallback)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + wid;

    if (bits == 4 && gsize == 128 && (cols & 255) == 0) {
        int t0 = (B == 1) ? 0 : (blockIdx.y * 8);
        if (t0 >= B) return;
        int t_cnt = B - t0;
        if (t_cnt > 8) t_cnt = 8;

        __shared__ float snf4[16][32];
        for (int i = threadIdx.x; i < 512; i += 256) snf4[i >> 5][i & 31] = NF4_C[i >> 5];
        if (t_cnt == 1 && cols <= N2_Q_DIM) {
            __shared__ float sx[N2_Q_DIM];
            const float* xrow = X + t0 * cols;
            for (int c = threadIdx.x; c < cols; c += 256) sx[c] = xrow[c];
            __syncthreads();
            if (r >= rows) return;

            const unsigned int* __restrict__ q32 = (const unsigned int*)(q_ptr + (unsigned long long)r * ((unsigned long long)cols >> 1));
            const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r * (cols >> 7);
            int n_steps = cols >> 8;
            float acc = 0.0f;
            #pragma unroll 4
            for (int p = 0; p < n_steps; ++p) {
                float sc = fp16_to_f32(sc_row[p * 2 + (lane >> 4)]);
                unsigned int w32 = q32[p * 32 + lane];
                int c = p * 256 + lane * 8;
                const float4 x0 = *((const float4*)(sx + c));
                const float4 x1 = *((const float4*)(sx + c + 4));
                float sub =
                    snf4[w32 & 15u][lane] * x0.x +
                    snf4[(w32 >> 4) & 15u][lane] * x0.y +
                    snf4[(w32 >> 8) & 15u][lane] * x0.z +
                    snf4[(w32 >> 12) & 15u][lane] * x0.w +
                    snf4[(w32 >> 16) & 15u][lane] * x1.x +
                    snf4[(w32 >> 20) & 15u][lane] * x1.y +
                    snf4[(w32 >> 24) & 15u][lane] * x1.z +
                    snf4[(w32 >> 28) & 15u][lane] * x1.w;
                acc += sub * sc;
            }
            acc = warp_sum(acc);
            if (lane == 0) out[t0 * rows + r] = acc;
            return;
        }
        if (t_cnt == 1) {
            // Tiled shared-memory input for cols > N2_Q_DIM (e.g. draft mlp.down_proj cols=9216)
            __shared__ float sx_tile[256];
            const unsigned int* __restrict__ q32 = (const unsigned int*)(q_ptr + (unsigned long long)r * ((unsigned long long)cols >> 1));
            const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r * (cols >> 7);
            const float* xrow = X + t0 * cols;
            int n_steps = cols >> 8;
            float acc = 0.0f;
            for (int p = 0; p < n_steps; ++p) {
                sx_tile[threadIdx.x] = xrow[p * 256 + threadIdx.x];
                __syncthreads();
                if (r < rows) {
                    float sc = fp16_to_f32(sc_row[p * 2 + (lane >> 4)]);
                    unsigned int w32 = q32[p * 32 + lane];
                    int lc = lane * 8;
                    const float4 x0 = *reinterpret_cast<const float4*>(sx_tile + lc);
                    const float4 x1 = *reinterpret_cast<const float4*>(sx_tile + lc + 4);
                    float sub =
                        snf4[w32 & 15u][lane] * x0.x +
                        snf4[(w32 >> 4) & 15u][lane] * x0.y +
                        snf4[(w32 >> 8) & 15u][lane] * x0.z +
                        snf4[(w32 >> 12) & 15u][lane] * x0.w +
                        snf4[(w32 >> 16) & 15u][lane] * x1.x +
                        snf4[(w32 >> 20) & 15u][lane] * x1.y +
                        snf4[(w32 >> 24) & 15u][lane] * x1.z +
                        snf4[(w32 >> 28) & 15u][lane] * x1.w;
                    acc += sub * sc;
                }
                __syncthreads();
            }
            if (r < rows) {
                acc = warp_sum(acc);
                if (lane == 0) out[t0 * rows + r] = acc;
            }
            return;
        }
        // Direct L1/L2 input reads for small-batch t_cnt in 2..8 (no per-step barriers)
        __syncthreads();
        if (r >= rows) return;

        const unsigned int* __restrict__ q32 = (const unsigned int*)(q_ptr + (unsigned long long)r * ((unsigned long long)cols >> 1));
        const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r * (cols >> 7);
        int n_steps = cols >> 8;
        float acc[8] = {};
        for (int p = 0; p < n_steps; ++p) {
            float sc = fp16_to_f32(sc_row[p * 2 + (lane >> 4)]);
            unsigned int w32 = q32[p * 32 + lane];
            float w0 = snf4[w32 & 15u][lane] * sc;
            float w1 = snf4[(w32 >> 4) & 15u][lane] * sc;
            float w2 = snf4[(w32 >> 8) & 15u][lane] * sc;
            float w3 = snf4[(w32 >> 12) & 15u][lane] * sc;
            float w4 = snf4[(w32 >> 16) & 15u][lane] * sc;
            float w5 = snf4[(w32 >> 20) & 15u][lane] * sc;
            float w6 = snf4[(w32 >> 24) & 15u][lane] * sc;
            float w7 = snf4[(w32 >> 28) & 15u][lane] * sc;
            int c = p * 256 + lane * 8;
            for (int k = 0; k < t_cnt; ++k) {
                const float4 a = *((const float4*)(X + (t0 + k) * cols + c));
                const float4 b = *((const float4*)(X + (t0 + k) * cols + c + 4));
                acc[k] += w0*a.x + w1*a.y + w2*a.z + w3*a.w + w4*b.x + w5*b.y + w6*b.z + w7*b.w;
            }
        }
        for (int k = 0; k < t_cnt; ++k) {
            float s = warp_sum(acc[k]);
            if (lane == 0) out[(t0 + k) * rows + r] = s;
        }
        return;
    }

    if (bits == 5 && gsize == 128 && (cols & 127) == 0 && cols <= N2_Q_DIM) {
        int t0 = (B == 1) ? 0 : (blockIdx.y * 8);
        if (t0 >= B) return;
        int t_cnt = B - t0;
        if (t_cnt > 8) t_cnt = 8;

        __shared__ float snf5[32][32];
        for (int i = threadIdx.x; i < 1024; i += 256) snf5[i >> 5][i & 31] = NF5_C[i >> 5];
        if (t_cnt == 1) {
            __shared__ float sx[N2_Q_DIM];
            const float* xrow = X + t0 * cols;
            for (int c = threadIdx.x; c < cols; c += 256) sx[c] = xrow[c];
            __syncthreads();
            if (r >= rows) return;

            const unsigned char* __restrict__ q_row = q_ptr + (unsigned long long)r * ((unsigned long long)cols * 5ull / 8ull);
            const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r * (cols >> 7);
            int n_grp = cols >> 7;
            int bit_off = lane * 20;
            int wi = bit_off >> 5;
            int sh = bit_off & 31;
            int wi1 = (wi + 1) & 31;
            float acc = 0.0f;
            for (int g = 0; g < n_grp; ++g) {
                float sc = fp16_to_f32(sc_row[g]);
                const unsigned int* q32 = reinterpret_cast<const unsigned int*>(q_row + g * 80);
                unsigned int w = (lane < 20) ? q32[lane] : 0u;
                unsigned int lo = __shfl_sync(0xFFFFFFFFu, w, wi);
                unsigned int hi = __shfl_sync(0xFFFFFFFFu, w, wi1);
                unsigned int v = __funnelshift_r(lo, hi, sh);
                const float4 xv = *((const float4*)(sx + g * 128 + lane * 4));
                float sub =
                    snf5[v & 31u][lane] * xv.x +
                    snf5[(v >> 5) & 31u][lane] * xv.y +
                    snf5[(v >> 10) & 31u][lane] * xv.z +
                    snf5[(v >> 15) & 31u][lane] * xv.w;
                acc += sub * sc;
            }
            acc = warp_sum(acc);
            if (lane == 0) out[t0 * rows + r] = acc;
            return;
        }
        __syncthreads();
        if (r >= rows) return;

        const unsigned char* __restrict__ q_row = q_ptr + (unsigned long long)r * ((unsigned long long)cols * 5ull / 8ull);
        const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r * (cols >> 7);
        int n_grp = cols >> 7;
        int bit_off = lane * 20;
        int wi = bit_off >> 5;
        int sh = bit_off & 31;
        int wi1 = (wi + 1) & 31;
        float acc[8] = {};
        for (int g = 0; g < n_grp; ++g) {
            float sc = fp16_to_f32(sc_row[g]);
            const unsigned int* q32 = reinterpret_cast<const unsigned int*>(q_row + g * 80);
            unsigned int w = (lane < 20) ? q32[lane] : 0u;
            unsigned int lo = __shfl_sync(0xFFFFFFFFu, w, wi);
            unsigned int hi = __shfl_sync(0xFFFFFFFFu, w, wi1);
            unsigned int v = __funnelshift_r(lo, hi, sh);
            float w0 = snf5[v & 31u][lane] * sc;
            float w1 = snf5[(v >> 5) & 31u][lane] * sc;
            float w2 = snf5[(v >> 10) & 31u][lane] * sc;
            float w3 = snf5[(v >> 15) & 31u][lane] * sc;
            int c = g * 128 + lane * 4;
            for (int k = 0; k < t_cnt; ++k) {
                const float4 x = *((const float4*)(X + (t0 + k) * cols + c));
                acc[k] += w0*x.x + w1*x.y + w2*x.z + w3*x.w;
            }
        }
        for (int k = 0; k < t_cnt; ++k) {
            float s = warp_sum(acc[k]);
            if (lane == 0) out[(t0 + k) * rows + r] = s;
        }
        return;
    }

    int t0 = blockIdx.y * 4;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 4) t_cnt = 4;
    if (r >= rows) return;

    const unsigned char* q_row = q_ptr + (unsigned long long)r * ((unsigned long long)cols * bits / 8);
    const unsigned short* sc_row = sc_ptr + (unsigned long long)r * (cols / gsize);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (bits == 4) {
        int n_grp = cols / gsize;
        int pairs_per_grp = gsize / 4; // 128/4 = 32 -> exact 1 ushort per lane!
        const unsigned short* q16 = (const unsigned short*)q_row;
        for (int g = 0; g < n_grp; ++g) {
            float sc = fp16_to_f32(sc_row[g]);
            for (int p = lane; p < pairs_per_grp; p += 32) {
                unsigned short word = q16[g * pairs_per_grp + p];
                float w0 = NF4_C[word & 15u] * sc;
                float w1 = NF4_C[(word >> 4) & 15u] * sc;
                float w2 = NF4_C[(word >> 8) & 15u] * sc;
                float w3 = NF4_C[(word >> 12) & 15u] * sc;
                int c = g * gsize + p * 4;
                const float4 x0 = *((const float4*)(X + (t0 + 0) * cols + c));
                acc0 += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w;
                if (t_cnt > 1) {
                    const float4 x1 = *((const float4*)(X + (t0 + 1) * cols + c));
                    acc1 += w0 * x1.x + w1 * x1.y + w2 * x1.z + w3 * x1.w;
                }
                if (t_cnt > 2) {
                    const float4 x2 = *((const float4*)(X + (t0 + 2) * cols + c));
                    acc2 += w0 * x2.x + w1 * x2.y + w2 * x2.z + w3 * x2.w;
                }
                if (t_cnt > 3) {
                    const float4 x3 = *((const float4*)(X + (t0 + 3) * cols + c));
                    acc3 += w0 * x3.x + w1 * x3.y + w2 * x3.z + w3 * x3.w;
                }
            }
        }
    } else {
        const float* tbl = (bits == 3) ? NF3_C : NF5_C;
        unsigned int mask = (1u << bits) - 1u;
        for (int i = lane; i < cols; i += 32) {
            int g = i / gsize;
            float sc = fp16_to_f32(sc_row[g]);
            int bit_off = i * bits;
            int bo = bit_off >> 3;
            unsigned int v = q_row[bo] | ((unsigned int)q_row[bo + 1] << 8);
            float w = tbl[(v >> (bit_off & 7)) & mask] * sc;
            acc0 += w * X[(t0 + 0) * cols + i];
            if (t_cnt > 1) acc1 += w * X[(t0 + 1) * cols + i];
            if (t_cnt > 2) acc2 += w * X[(t0 + 2) * cols + i];
            if (t_cnt > 3) acc3 += w * X[(t0 + 3) * cols + i];
        }
    }

    acc0 = warp_sum(acc0);
    if (t_cnt > 1) acc1 = warp_sum(acc1);
    if (t_cnt > 2) acc2 = warp_sum(acc2);
    if (t_cnt > 3) acc3 = warp_sum(acc3);
    if (lane == 0) {
        out[(t0 + 0) * rows + r] = acc0;
        if (t_cnt > 1) out[(t0 + 1) * rows + r] = acc1;
        if (t_cnt > 2) out[(t0 + 2) * rows + r] = acc2;
        if (t_cnt > 3) out[(t0 + 3) * rows + r] = acc3;
    }
}

extern "C" __global__ void k_matvec_nf4_multi3_b1(
    const unsigned char* __restrict__ q0, const unsigned short* __restrict__ sc0, float* __restrict__ out0, int rows0,
    const unsigned char* __restrict__ q1, const unsigned short* __restrict__ sc1, float* __restrict__ out1, int rows1,
    const unsigned char* __restrict__ q2, const unsigned short* __restrict__ sc2, float* __restrict__ out2, int rows2,
    const float* __restrict__ X, int cols
) {
    // Merged Q + RPB + O_GATE decode matvec (all NF4 gsize=128, sharing X; rows0/1/2 multiples of 8)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gr = blockIdx.x * 8 + wid;
    int total_rows = rows0 + rows1 + rows2;

    __shared__ float snf4[16][32];
    __shared__ float sx[N2_Q_DIM];
    for (int i = threadIdx.x; i < 512; i += 256) snf4[i >> 5][i & 31] = NF4_C[i >> 5];
    for (int c = threadIdx.x; c < cols; c += 256) sx[c] = X[c];
    __syncthreads();
    if (gr >= total_rows) return;

    const unsigned char* __restrict__ q_ptr;
    const unsigned short* __restrict__ sc_ptr;
    float* __restrict__ out_ptr;
    int r;
    if (gr < rows0) {
        q_ptr = q0; sc_ptr = sc0; out_ptr = out0; r = gr;
    } else if (gr < rows0 + rows1) {
        q_ptr = q1; sc_ptr = sc1; out_ptr = out1; r = gr - rows0;
    } else {
        q_ptr = q2; sc_ptr = sc2; out_ptr = out2; r = gr - rows0 - rows1;
    }

    const unsigned int* __restrict__ q32 = (const unsigned int*)(q_ptr + (unsigned long long)r * ((unsigned long long)cols >> 1));
    const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r * (cols >> 7);
    int n_steps = cols >> 8;
    float acc = 0.0f;
    #pragma unroll 4
    for (int p = 0; p < n_steps; ++p) {
        float sc = fp16_to_f32(sc_row[p * 2 + (lane >> 4)]);
        unsigned int w32 = q32[p * 32 + lane];
        int c = p * 256 + lane * 8;
        const float4 x0 = *((const float4*)(sx + c));
        const float4 x1 = *((const float4*)(sx + c + 4));
        float sub =
            snf4[w32 & 15u][lane] * x0.x +
            snf4[(w32 >> 4) & 15u][lane] * x0.y +
            snf4[(w32 >> 8) & 15u][lane] * x0.z +
            snf4[(w32 >> 12) & 15u][lane] * x0.w +
            snf4[(w32 >> 16) & 15u][lane] * x1.x +
            snf4[(w32 >> 20) & 15u][lane] * x1.y +
            snf4[(w32 >> 24) & 15u][lane] * x1.z +
            snf4[(w32 >> 28) & 15u][lane] * x1.w;
        acc += sub * sc;
    }
    acc = warp_sum(acc);
    if (lane == 0) out_ptr[r] = acc;
}

extern "C" __global__ void k_matvec_nf_pair_b1(
    const unsigned char* __restrict__ q0, const unsigned short* __restrict__ sc0, const float* __restrict__ X0, float* __restrict__ out0, int bits0,
    const unsigned char* __restrict__ q1, const unsigned short* __restrict__ sc1, const float* __restrict__ X1, float* __restrict__ out1, int bits1,
    int rows, int cols
) {
    // Merged K + V decode matvec: blockIdx.y==0 -> K, blockIdx.y==1 -> V (each NF4 or NF5, gsize=128)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + wid;
    int which = blockIdx.y;
    const unsigned char* __restrict__ q_ptr = which ? q1 : q0;
    const unsigned short* __restrict__ sc_ptr = which ? sc1 : sc0;
    const float* __restrict__ X = which ? X1 : X0;
    float* __restrict__ out_ptr = which ? out1 : out0;
    int bits = which ? bits1 : bits0;

    __shared__ float snf[32][32];
    __shared__ float sx[N2_Q_DIM];
    if (bits == 4) {
        for (int i = threadIdx.x; i < 512; i += 256) snf[i >> 5][i & 31] = NF4_C[i >> 5];
    } else {
        for (int i = threadIdx.x; i < 1024; i += 256) snf[i >> 5][i & 31] = NF5_C[i >> 5];
    }
    for (int c = threadIdx.x; c < cols; c += 256) sx[c] = X[c];
    __syncthreads();
    if (r >= rows) return;

    float acc = 0.0f;
    if (bits == 4) {
        const unsigned int* __restrict__ q32 = (const unsigned int*)(q_ptr + (unsigned long long)r * ((unsigned long long)cols >> 1));
        const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r * (cols >> 7);
        int n_steps = cols >> 8;
        #pragma unroll 4
        for (int p = 0; p < n_steps; ++p) {
            float sc = fp16_to_f32(sc_row[p * 2 + (lane >> 4)]);
            unsigned int w32 = q32[p * 32 + lane];
            int c = p * 256 + lane * 8;
            const float4 x0 = *((const float4*)(sx + c));
            const float4 x1 = *((const float4*)(sx + c + 4));
            float sub =
                snf[w32 & 15u][lane] * x0.x +
                snf[(w32 >> 4) & 15u][lane] * x0.y +
                snf[(w32 >> 8) & 15u][lane] * x0.z +
                snf[(w32 >> 12) & 15u][lane] * x0.w +
                snf[(w32 >> 16) & 15u][lane] * x1.x +
                snf[(w32 >> 20) & 15u][lane] * x1.y +
                snf[(w32 >> 24) & 15u][lane] * x1.z +
                snf[(w32 >> 28) & 15u][lane] * x1.w;
            acc += sub * sc;
        }
    } else {
        const unsigned char* __restrict__ q_row = q_ptr + (unsigned long long)r * ((unsigned long long)cols * 5ull / 8ull);
        const unsigned short* __restrict__ sc_row = sc_ptr + (unsigned long long)r * (cols >> 7);
        int n_grp = cols >> 7;
        int bit_off = lane * 20;
        int wi = bit_off >> 5;
        int sh = bit_off & 31;
        int wi1 = (wi + 1) & 31;
        for (int g = 0; g < n_grp; ++g) {
            float sc = fp16_to_f32(sc_row[g]);
            const unsigned int* q32 = reinterpret_cast<const unsigned int*>(q_row + g * 80);
            unsigned int w = (lane < 20) ? q32[lane] : 0u;
            unsigned int lo = __shfl_sync(0xFFFFFFFFu, w, wi);
            unsigned int hi = __shfl_sync(0xFFFFFFFFu, w, wi1);
            unsigned int v = __funnelshift_r(lo, hi, sh);
            const float4 xv = *((const float4*)(sx + g * 128 + lane * 4));
            float sub =
                snf[v & 31u][lane] * xv.x +
                snf[(v >> 5) & 31u][lane] * xv.y +
                snf[(v >> 10) & 31u][lane] * xv.z +
                snf[(v >> 15) & 31u][lane] * xv.w;
            acc += sub * sc;
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) out_ptr[r] = acc;
}

extern "C" __global__ void k_msg_gate_fg_mg_apply_q8_c64(
    const unsigned char* __restrict__ w_fg,
    const unsigned char* __restrict__ w_mg,
    const float* __restrict__ z,
    const float* __restrict__ cur,
    const float* __restrict__ prev,
    float* __restrict__ out,
    int rows
) {
    // Fused forget_gate_proj + message_gate_proj (both q8 g64, cols=64) + apply
    // grid: ((rows + 7) / 8, B, 1), block: 256 (8 warps, 1 warp/row)
    int t = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + wid;

    __shared__ float sz[64];
    if (threadIdx.x < 64) sz[threadIdx.x] = z[t * 64 + threadIdx.x];
    __syncthreads();
    if (r >= rows) return;

    const unsigned short* fg_sc_row = (const unsigned short*)(w_fg + (unsigned long long)rows * 64ull);
    const unsigned short* mg_sc_row = (const unsigned short*)(w_mg + (unsigned long long)rows * 64ull);
    float s_fg = fp16_to_f32(fg_sc_row[r]);
    float s_mg = fp16_to_f32(mg_sc_row[r]);

    const unsigned short* q_fg = (const unsigned short*)(w_fg + (unsigned long long)r * 64ull);
    const unsigned short* q_mg = (const unsigned short*)(w_mg + (unsigned long long)r * 64ull);
    unsigned short uf = q_fg[lane];
    unsigned short um = q_mg[lane];
    float z0 = sz[lane * 2];
    float z1 = sz[lane * 2 + 1];
    float af = (float)((int)(uf & 255u) - 127) * z0 + (float)((int)(uf >> 8) - 127) * z1;
    float am = (float)((int)(um & 255u) - 127) * z0 + (float)((int)(um >> 8) - 127) * z1;
    af = warp_sum(af) * s_fg;
    am = warp_sum(am) * s_mg;
    if (lane == 0) {
        int idx = t * rows + r;
        out[idx] = (1.0f - tanhf(af)) * cur[idx] + tanhf(am) * prev[idx];
    }
}

extern "C" __global__ void k_gemm_q8_t32(
    const unsigned char* __restrict__ raw_ptr, const float* __restrict__ X, float* __restrict__ out, int rows, int cols, int B
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + wid;
    int t0 = blockIdx.y * 32;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 32) t_cnt = 32;

    __shared__ float sx[32][128];
    const unsigned int* __restrict__ q32 = (const unsigned int*)(raw_ptr + (unsigned long long)r * cols);
    const unsigned short* __restrict__ sc_row = (const unsigned short*)(raw_ptr + (unsigned long long)rows * cols) + (unsigned long long)r * (cols >> 6);
    int n_steps = cols >> 7;
    float acc[32] = {};

    for (int p = 0; p < n_steps; ++p) {
        int c_off = p * 128;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = s * 256 + threadIdx.x;
            int k = idx >> 5;
            int c4 = (idx & 31) << 2;
            if (k < t_cnt) {
                *reinterpret_cast<float4*>(&sx[k][c4]) = *reinterpret_cast<const float4*>(X + (t0 + k) * cols + c_off + c4);
            }
        }
        __syncthreads();
        if (r < rows) {
            float sc = fp16_to_f32(sc_row[p * 2 + (lane >> 4)]);
            unsigned int u4 = q32[p * 32 + lane];
            float w0 = (float)((int)(u4 & 255u) - 127) * sc;
            float w1 = (float)((int)((u4 >> 8) & 255u) - 127) * sc;
            float w2 = (float)((int)((u4 >> 16) & 255u) - 127) * sc;
            float w3 = (float)((int)(u4 >> 24) - 127) * sc;
            int lc = lane * 4;
            for (int k = 0; k < t_cnt; ++k) {
                const float4 xv = *reinterpret_cast<const float4*>(&sx[k][lc]);
                acc[k] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
            }
        }
        __syncthreads();
    }
    if (r < rows) {
        for (int k = 0; k < t_cnt; ++k) {
            float s = warp_sum(acc[k]);
            if (lane == 0) out[(t0 + k) * rows + r] = s;
        }
    }
}

extern "C" __global__ void k_matvec_q8_g64(
    const unsigned char* __restrict__ raw_ptr, const float* __restrict__ X, float* __restrict__ out, int rows, int cols, int B
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + wid;
    int t0 = blockIdx.y * 4;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 4) t_cnt = 4;

    if (t_cnt == 1 && (cols & 127) == 0 && cols <= 4608) {
        __shared__ float sx[4608];
        const float* xrow = X + t0 * cols;
        for (int c = threadIdx.x; c < cols; c += 256) sx[c] = xrow[c];
        __syncthreads();
        if (r >= rows) return;

        const unsigned int* __restrict__ q32 = (const unsigned int*)(raw_ptr + (unsigned long long)r * cols);
        const unsigned short* __restrict__ sc_row = (const unsigned short*)(raw_ptr + (unsigned long long)rows * cols) + (unsigned long long)r * (cols >> 6);
        int n_steps = cols >> 7;
        float acc = 0.0f;
        for (int p = 0; p < n_steps; ++p) {
            float sc = fp16_to_f32(sc_row[p * 2 + (lane >> 4)]);
            unsigned int u4 = q32[p * 32 + lane];
            int c = p * 128 + lane * 4;
            const float4 xv = *((const float4*)(sx + c));
            float sub =
                (float)((int)(u4 & 255u) - 127) * xv.x +
                (float)((int)((u4 >> 8) & 255u) - 127) * xv.y +
                (float)((int)((u4 >> 16) & 255u) - 127) * xv.z +
                (float)((int)(u4 >> 24) - 127) * xv.w;
            acc += sub * sc;
        }
        acc = warp_sum(acc);
        if (lane == 0) out[t0 * rows + r] = acc;
        return;
    }

    if (r >= rows) return;

    const unsigned char* q_row = raw_ptr + (unsigned long long)r * cols;
    const unsigned short* sc_row = (const unsigned short*)(raw_ptr + (unsigned long long)rows * cols) + (unsigned long long)r * (cols / 64);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const unsigned short* q16 = (const unsigned short*)q_row;
    int n_grp = cols / 64;
    for (int g = 0; g < n_grp; ++g) {
        float sc = fp16_to_f32(sc_row[g]);
        // 64 elements = 32 pairs -> 1 pair per lane!
        unsigned short u2 = q16[g * 32 + lane];
        float w0 = (float)((int)(u2 & 255u) - 127) * sc;
        float w1 = (float)((int)(u2 >> 8) - 127) * sc;
        int c = g * 64 + lane * 2;
        const float2 x0 = *((const float2*)(X + (t0 + 0) * cols + c));
        acc0 += w0 * x0.x + w1 * x0.y;
        if (t_cnt > 1) { const float2 x1 = *((const float2*)(X + (t0 + 1) * cols + c)); acc1 += w0 * x1.x + w1 * x1.y; }
        if (t_cnt > 2) { const float2 x2 = *((const float2*)(X + (t0 + 2) * cols + c)); acc2 += w0 * x2.x + w1 * x2.y; }
        if (t_cnt > 3) { const float2 x3 = *((const float2*)(X + (t0 + 3) * cols + c)); acc3 += w0 * x3.x + w1 * x3.y; }
    }
    acc0 = warp_sum(acc0);
    if (t_cnt > 1) acc1 = warp_sum(acc1);
    if (t_cnt > 2) acc2 = warp_sum(acc2);
    if (t_cnt > 3) acc3 = warp_sum(acc3);
    if (lane == 0) {
        out[(t0 + 0) * rows + r] = acc0;
        if (t_cnt > 1) out[(t0 + 1) * rows + r] = acc1;
        if (t_cnt > 2) out[(t0 + 2) * rows + r] = acc2;
        if (t_cnt > 3) out[(t0 + 3) * rows + r] = acc3;
    }
}

extern "C" __global__ void k_matvec_bf16(
    const unsigned short* __restrict__ w_bf16, const float* __restrict__ X, float* __restrict__ out, int rows, int cols, int B
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + wid;
    int t0 = blockIdx.y * 4;
    if (r >= rows || t0 >= B) return;
    int t_cnt = B - t0; if (t_cnt > 4) t_cnt = 4;
    const unsigned short* wr = w_bf16 + (unsigned long long)r * cols;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int i = lane; i < cols; i += 32) {
        float w = bf16_to_f32(wr[i]);
        a0 += w * X[(t0 + 0) * cols + i];
        if (t_cnt > 1) a1 += w * X[(t0 + 1) * cols + i];
        if (t_cnt > 2) a2 += w * X[(t0 + 2) * cols + i];
        if (t_cnt > 3) a3 += w * X[(t0 + 3) * cols + i];
    }
    a0 = warp_sum(a0); if (t_cnt > 1) a1 = warp_sum(a1); if (t_cnt > 2) a2 = warp_sum(a2); if (t_cnt > 3) a3 = warp_sum(a3);
    if (lane == 0) {
        out[(t0 + 0) * rows + r] = a0;
        if (t_cnt > 1) out[(t0 + 1) * rows + r] = a1;
        if (t_cnt > 2) out[(t0 + 2) * rows + r] = a2;
        if (t_cnt > 3) out[(t0 + 3) * rows + r] = a3;
    }
}

extern "C" __global__ void k_mul_bf16(float* dst, const unsigned short* w_bf16, int cols, int B) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < B * cols) dst[idx] *= bf16_to_f32(w_bf16[idx % cols]);
}

extern "C" __global__ void k_sconv_static(
    float* ring4, const float* w_f32, float* X, int dim, int B,
    float* snap_base, unsigned long long snap_stride, unsigned long long snap_off
) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= dim) return;
    float* r = ring4 + d * 4;
    const float* w = w_f32 + d * 4;
    float r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int t = 0; t < B; ++t) {
        float xd = X[t * dim + d];
        r0 = r1; r1 = r2; r2 = r3; r3 = xd;
        float conv = r0 * w0 + r1 * w1 + r2 * w2 + r3 * w3;
        X[t * dim + d] = (conv + xd) * 0.4472135954999579f;
        if (snap_base) {
            float* sb = snap_base + t * snap_stride + snap_off + d * 4;
            sb[0] = r0; sb[1] = r1; sb[2] = r2; sb[3] = r3;
        }
    }
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
}

extern "C" __global__ void k_sconv_dyn(
    float* ring4, const unsigned short* stat_bf16, const float* dyn_w, float* X, int dim, int B,
    float* snap_base, unsigned long long snap_stride, unsigned long long snap_off
) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= dim) return;
    int kv_h = d >> 7;
    float* r = ring4 + d * 4;
    float r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
    float sw0 = bf16_to_f32(stat_bf16[0 * dim + d]);
    float sw1 = bf16_to_f32(stat_bf16[1 * dim + d]);
    float sw2 = bf16_to_f32(stat_bf16[2 * dim + d]);
    float sw3 = bf16_to_f32(stat_bf16[3 * dim + d]);
    for (int t = 0; t < B; ++t) {
        float xd = X[t * dim + d];
        r3 = r2; r2 = r1; r1 = r0; r0 = xd;
        const float* dw = dyn_w + t * 32 + kv_h * 4;
        float conv = r0 * (sw0 + dw[0]) + r1 * (sw1 + dw[1]) + r2 * (sw2 + dw[2]) + r3 * (sw3 + dw[3]);
        X[t * dim + d] = (conv + xd) * (1.0f / 3.0f);
        if (snap_base) {
            float* sb = snap_base + t * snap_stride + snap_off + d * 4;
            sb[0] = r0; sb[1] = r1; sb[2] = r2; sb[3] = r3;
        }
    }
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
}

extern "C" __global__ void k_q_post(float* q, int pos0, int n_heads, const int* pos0_ptr) {
    int head = blockIdx.x;
    int t = blockIdx.y;
    int pos = (pos0_ptr ? *pos0_ptr : pos0) + t;
    float* qh = q + (t * n_heads + head) * N2_HEAD_DIM;
    int d = threadIdx.x; // 128 threads = 4 warps
    float v = qh[d];
    float ss = v * v;
    __shared__ float ws[4];
    int wid = d >> 5, lane = d & 31;
    ss = warp_sum(ss);
    if (lane == 0) ws[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (d < 4) ? ws[d] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (d == 0) {
            float norm = sqrtf(tot + 1e-12f);
            float sc = fminf(1.0f, 22.627417f / (norm + 1e-6f));
            float ls = 1.0f + 0.1f * logf(fmaxf(1.0f, (float)(pos + 1) / 8192.0f));
            ws[0] = sc * ls;
        }
    }
    __syncthreads();
    qh[d] = v * ws[0];
}

extern "C" __global__ void k_kv_post_store_fp16(
    const float* k_in, const float* v_in,
    unsigned short* k_cache, unsigned short* v_cache,
    int pos0, int local_l, int n_kv_heads, const int* pos0_ptr
) {
    int head = blockIdx.x;
    int t = blockIdx.y;
    int pos = (pos0_ptr ? *pos0_ptr : pos0) + t;
    int d = threadIdx.x; // 128 threads
    float kv = k_in[(t * n_kv_heads + head) * N2_HEAD_DIM + d];
    float vv = v_in[(t * n_kv_heads + head) * N2_HEAD_DIM + d];

    float kss = kv * kv, vss = vv * vv;
    __shared__ float wks[4], wvs[4];
    int wid = d >> 5, lane = d & 31;
    kss = warp_sum(kss); vss = warp_sum(vss);
    if (lane == 0) { wks[wid] = kss; wvs[wid] = vss; }
    __syncthreads();
    if (wid == 0) {
        float kt = (d < 4) ? wks[d] : 0.0f;
        float vt = (d < 4) ? wvs[d] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) {
            kt += __shfl_down_sync(0xFFFFFFFFu, kt, off);
            vt += __shfl_down_sync(0xFFFFFFFFu, vt, off);
        }
        if (d == 0) {
            float kn = sqrtf(kt + 1e-12f);
            wks[0] = fminf(1.0f, 22.627417f / (kn + 1e-6f));
            wvs[0] = rsqrtf(vt / (float)(N2_HEAD_DIM) + 1e-6f);
        }
    }
    __syncthreads();
    int slot = local_l ? (pos & N2_SLIDING_MASK) : pos;
    int out_idx = (slot * n_kv_heads + head) * N2_HEAD_DIM + d;
    k_cache[out_idx] = f32_to_fp16(kv * wks[0]);
    v_cache[out_idx] = f32_to_fp16(vv * wvs[0]);
}

extern "C" __global__ void k_kv_post_store_q4(
    const float* k_in, const float* v_in,
    unsigned char* k_q4, unsigned short* k_sc,
    unsigned char* v_q4, unsigned short* v_sc,
    int pos0, int local_l, int n_kv_heads, const int* pos0_ptr
) {
    int head = blockIdx.x;
    int t = blockIdx.y;
    int pos = (pos0_ptr ? *pos0_ptr : pos0) + t;
    int d = threadIdx.x; // 128 threads = 4 warps of 32
    float kv = k_in[(t * n_kv_heads + head) * N2_HEAD_DIM + d];
    float vv = v_in[(t * n_kv_heads + head) * N2_HEAD_DIM + d];

    float kss = kv * kv, vss = vv * vv;
    __shared__ float wks[4], wvs[4];
    int wid = d >> 5, lane = d & 31;
    kss = warp_sum(kss); vss = warp_sum(vss);
    if (lane == 0) { wks[wid] = kss; wvs[wid] = vss; }
    __syncthreads();
    if (wid == 0) {
        float kt = (d < 4) ? wks[d] : 0.0f;
        float vt = (d < 4) ? wvs[d] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) {
            kt += __shfl_down_sync(0xFFFFFFFFu, kt, off);
            vt += __shfl_down_sync(0xFFFFFFFFu, vt, off);
        }
        if (d == 0) {
            float kn = sqrtf(kt + 1e-12f);
            wks[0] = fminf(1.0f, 22.627417f / (kn + 1e-6f));
            wvs[0] = rsqrtf(vt / (float)(N2_HEAD_DIM) + 1e-6f);
        }
    }
    __syncthreads();
    kv *= wks[0];
    vv *= wvs[0];

    float km = fabsf(kv), vm = fabsf(vv);
    for (int off = 16; off > 0; off >>= 1) {
        km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
        vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
    }
    float sk = fmaxf(km * 0.14285714285714285f, 1e-8f); // / 7.0f
    float sv = fmaxf(vm * 0.14285714285714285f, 1e-8f);
    int qk = __float2int_rn(kv / sk); if (qk < -7) qk = -7; if (qk > 7) qk = 7; qk += 8;
    int qv = __float2int_rn(vv / sv); if (qv < -7) qv = -7; if (qv > 7) qv = 7; qv += 8;
    int qk_odd = __shfl_xor_sync(0xFFFFFFFFu, qk, 1);
    int qv_odd = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);

    int slot = local_l ? (pos & N2_SLIDING_MASK) : pos;
    int head_slot = slot * n_kv_heads + head;
    if (lane == 0) {
        k_sc[head_slot * 4 + wid] = f32_to_fp16(sk);
        v_sc[head_slot * 4 + wid] = f32_to_fp16(sv);
    }
    if ((lane & 1) == 0) {
        int boff = head_slot * 64 + wid * 16 + (lane >> 1);
        k_q4[boff] = static_cast<unsigned char>(qk | (qk_odd << 4));
        v_q4[boff] = static_cast<unsigned char>(qv | (qv_odd << 4));
    }
}

extern "C" __global__ void k_kv_post_store_q8(
    const float* k_in, const float* v_in,
    signed char* k_q8, unsigned short* k_sc,
    signed char* v_q8, unsigned short* v_sc,
    int pos0, int local_l, int n_kv_heads, const int* pos0_ptr
) {
    int head = blockIdx.x;
    int t = blockIdx.y;
    int pos = (pos0_ptr ? *pos0_ptr : pos0) + t;
    int d = threadIdx.x; // 128 threads = 4 warps of 32
    float kv = k_in[(t * n_kv_heads + head) * N2_HEAD_DIM + d];
    float vv = v_in[(t * n_kv_heads + head) * N2_HEAD_DIM + d];

    float kss = kv * kv, vss = vv * vv;
    __shared__ float wks[4], wvs[4];
    int wid = d >> 5, lane = d & 31;
    kss = warp_sum(kss); vss = warp_sum(vss);
    if (lane == 0) { wks[wid] = kss; wvs[wid] = vss; }
    __syncthreads();
    if (wid == 0) {
        float kt = (d < 4) ? wks[d] : 0.0f;
        float vt = (d < 4) ? wvs[d] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) {
            kt += __shfl_down_sync(0xFFFFFFFFu, kt, off);
            vt += __shfl_down_sync(0xFFFFFFFFu, vt, off);
        }
        if (d == 0) {
            float kn = sqrtf(kt + 1e-12f);
            wks[0] = fminf(1.0f, 22.627417f / (kn + 1e-6f));
            wvs[0] = rsqrtf(vt / (float)(N2_HEAD_DIM) + 1e-6f);
        }
    }
    __syncthreads();
    kv *= wks[0];
    vv *= wvs[0];

    float km = fabsf(kv), vm = fabsf(vv);
    for (int off = 16; off > 0; off >>= 1) {
        km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
        vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
    }
    float sk = fmaxf(km / 127.0f, 1e-8f);
    float sv = fmaxf(vm / 127.0f, 1e-8f);
    int qk = __float2int_rn(kv / sk); if (qk < -127) qk = -127; if (qk > 127) qk = 127;
    int qv = __float2int_rn(vv / sv); if (qv < -127) qv = -127; if (qv > 127) qv = 127;

    int slot = local_l ? (pos & N2_SLIDING_MASK) : pos;
    int head_slot = slot * n_kv_heads + head;
    if (lane == 0) {
        k_sc[head_slot * 4 + wid] = f32_to_fp16(sk);
        v_sc[head_slot * 4 + wid] = f32_to_fp16(sv);
    }
    k_q8[head_slot * N2_HEAD_DIM + d] = static_cast<signed char>(qk);
    v_q8[head_slot * N2_HEAD_DIM + d] = static_cast<signed char>(qv);
}

extern "C" __global__ void k_rpb_post(float* rpb_q, int pos0, int n_heads, const int* pos0_ptr) {
    int head = blockIdx.x; // warp per head? 1 block = 32 threads, d < 16
    int t = blockIdx.y;
    int pos = (pos0_ptr ? *pos0_ptr : pos0) + t;
    int d = threadIdx.x;
    if (d >= 16) return;
    float* rq = rpb_q + (t * n_heads + head) * N2_RPB_RANK;
    float v = rq[d];
    float ss = v * v;
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFu, ss, off);
    ss = __shfl_sync(0xFFFFu, ss, 0);
    float sc = fminf(1.0f, 8.0f / (sqrtf(ss + 1e-12f) + 1e-6f));
    float ls = 1.0f + 0.1f * logf(fmaxf(1.0f, (float)(pos + 1) / 8192.0f));
    rq[d] = v * sc * ls;
}

extern "C" __global__ void k_attn_prefill_mma(
    const float* __restrict__ q, const unsigned short* __restrict__ k_cache, const unsigned short* __restrict__ v_cache,
    const float* __restrict__ rpb_q, const unsigned short* __restrict__ rpb_proj,
    const unsigned short* __restrict__ sink_w, const float* __restrict__ h_q,
    float* __restrict__ attn_out, int pos0_val, int local_l, int B, const int* pos0_ptr
) {
#if __CUDA_ARCH__ >= 750
    // grid: (24, (B + 15) / 16, 1), block: 128 (4 warps)
    int pos0 = pos0_ptr ? *pos0_ptr : pos0_val;
    int head = blockIdx.x;
    int t0 = blockIdx.y * 16;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 16) t_cnt = 16;
    int kv_h = head / N2_GQA_RATIO;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;

    __shared__ unsigned int sQ[16][68];   // 16 x 128 fp16 (half2)
    __shared__ unsigned int sK[16][68];   // 16 x 128 fp16 (half2)
    __shared__ unsigned short sV[16][136]; // 16 x 128 fp16
    __shared__ float sRQ[16][N2_RPB_RANK];
    __shared__ float sS[16][16];
    __shared__ unsigned int sP[16][8];     // 16 x 16 fp16 (half2)
    __shared__ float s_mw[16], s_lw[16], s_alpha[16];

    // Load Q[16][128] -> sQ (128 threads, 16 floats/thread = 8 float2/thread)
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int idx = s * 128 + threadIdx.x; // 0..1023
        int qt = idx >> 6;               // 0..15
        int d2 = idx & 63;               // 0..63 (x2 = 0..126)
        if (qt < t_cnt) {
            const float2 qv = *((const float2*)(q + ((t0 + qt) * N2_N_HEADS + head) * N2_HEAD_DIM + d2 * 2));
            sQ[qt][d2] = f32x2_to_f16x2(qv.x, qv.y);
        } else {
            sQ[qt][d2] = 0u;
        }
    }
    // Load rpb_q[16][16] (256 floats -> 2/thread)
    for (int s = 0; s < 2; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 4;
        int l = idx & 15;
        sRQ[qt][l] = (qt < t_cnt) ? rpb_q[((t0 + qt) * N2_N_HEADS + head) * N2_RPB_RANK + l] : 0.0f;
    }
    // Compute s_sink[16] -> s_mw, s_lw (each of 4 warps handles 4 tokens? Or 16 tokens in 4 passes of 4 warps)
    for (int qt = wid; qt < t_cnt; qt += 4) {
        float sp = 0.0f;
        if (sink_w) {
            const unsigned short* sw = sink_w + head * N2_HIDDEN;
            const float* hqt = h_q + (t0 + qt) * N2_HIDDEN;
            for (int c = lane; c < N2_HIDDEN; c += 32) sp += bf16_to_f32(sw[c]) * hqt[c];
        }
        sp = warp_sum(sp);
        if (lane == 0) { s_mw[qt] = sp; s_lw[qt] = 1.0f; }
    }
    if (threadIdx.x < 16 && threadIdx.x >= t_cnt) {
        s_mw[threadIdx.x] = -1e30f;
        s_lw[threadIdx.x] = 1.0f;
    }
    __syncthreads();

    float accO[4][4] = {}; // per warp: 16 query rows x 32 dims (4 n8 tiles)
    int p_min = local_l ? max(0, (pos0 + t0) - N2_SLIDING_WINDOW + 1) : 0;
    int p_max = pos0 + t0 + t_cnt - 1;
    const float inv_sq = N2_INV_SQRT_HD;

    for (int p0 = p_min; p0 <= p_max; p0 += 16) {
        // Load K[16][128] & V[16][128] (128 threads x 8 uints = 1024 uints = 2048 halves)
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 128 + threadIdx.x;
            int kt = idx >> 6;
            int d2 = idx & 63;
            int p = p0 + kt;
            if (p <= p_max) {
                int slot = local_l ? (p & N2_SLIDING_MASK) : p;
                unsigned int kv = *((const unsigned int*)(k_cache + (slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + d2 * 2));
                unsigned int vv = *((const unsigned int*)(v_cache + (slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + d2 * 2));
                sK[kt][d2] = kv;
                *((unsigned int*)(&sV[kt][d2 * 2])) = vv;
            } else {
                sK[kt][d2] = 0u;
                *((unsigned int*)(&sV[kt][d2 * 2])) = 0u;
            }
        }
        __syncthreads();

        // Compute S[16][16] = Q * K^T using warps 0 and 1 (each computes 16 x 8)
        if (wid < 2) {
            float accS[4] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int k8 = kk * 8;
                unsigned int a0 = sQ[gid][k8 + tid];
                unsigned int a1 = sQ[gid + 8][k8 + tid];
                unsigned int a2 = sQ[gid][k8 + tid + 4];
                unsigned int a3 = sQ[gid + 8][k8 + tid + 4];
                int c0 = wid * 8 + gid;
                unsigned int b0 = sK[c0][k8 + tid];
                unsigned int b1 = sK[c0][k8 + tid + 4];
                mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
            }
            int c0 = wid * 8 + tid * 2;
            sS[gid][c0] = accS[0];
            sS[gid][c0 + 1] = accS[1];
            sS[gid + 8][c0] = accS[2];
            sS[gid + 8][c0 + 1] = accS[3];
        }
        __syncthreads();

        // Add RPB + causal mask + online softmax (each warp handles 4 rows? Wait: 16 rows, 4 rows/warp, 16 KV cols)
        // Easier: 16 threads? No, 128 threads: 8 threads per row (row = threadIdx.x >> 3, col_pair = threadIdx.x & 7)
        // Actually each row needs RPB (16-dim dot), causal mask, max, exp, sum -> 1 warp per 4 rows (lanes 0..15 for row A, 16..31 for row B)
        for (int r = wid; r < t_cnt; r += 4) {
            int pos = pos0 + t0 + r;
            float sc = -1e30f;
            if (lane < 16) {
                int p = p0 + lane;
                int delta = pos - p;
                if (p <= pos && (!local_l || delta < N2_SLIDING_WINDOW)) {
                    float rpb_b = 0.0f;
                    if (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW) {
                        for (int l = 0; l < N2_RPB_RANK; ++l) rpb_b += sRQ[r][l] * bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + delta]);
                    }
                    sc = sS[r][lane] * inv_sq + rpb_b;
                }
            }
            // Warp max over lanes 0..15
            float rmax = sc;
            for (int off = 8; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            rmax = __shfl_sync(0xFFFFFFFFu, rmax, 0);

            float m_old = s_mw[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = expf(m_old - m_new);
            float w = (lane < 16 && sc > -1e29f) ? expf(sc - m_new) : 0.0f;
            float rsum = w;
            for (int off = 8; off >= 1; off >>= 1) rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
            rsum = __shfl_sync(0xFFFFFFFFu, rsum, 0);

            if (lane == 0) {
                s_mw[r] = m_new;
                s_lw[r] = s_lw[r] * alpha + rsum;
                s_alpha[r] = alpha;
            }
            float w0 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2);
            float w1 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2 + 1);
            if (lane < 8) {
                sP[r][lane] = f32x2_to_f16x2(w0, w1);
            }
        }
        __syncthreads();

        // Rescale accO and compute accO += P * V (all 4 warps: warp wid handles d = wid*32 .. wid*32+31)
        float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
        float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
        unsigned int a0 = sP[gid][tid];
        unsigned int a1 = sP[gid + 8][tid];
        unsigned int a2 = sP[gid][tid + 4];
        unsigned int a3 = sP[gid + 8][tid + 4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            accO[ni][0] *= ag0; accO[ni][1] *= ag0;
            accO[ni][2] *= ag1; accO[ni][3] *= ag1;
            int d = wid * 32 + ni * 8 + gid;
            int k0 = tid * 2;
            unsigned int b0 = (unsigned int)sV[k0][d] | ((unsigned int)sV[k0 + 1][d] << 16);
            unsigned int b1 = (unsigned int)sV[k0 + 8][d] | ((unsigned int)sV[k0 + 9][d] << 16);
            mma_m16n8k16_f16(accO[ni][0], accO[ni][1], accO[ni][2], accO[ni][3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    // Write normalized output
    float l0 = (gid < t_cnt) ? (1.0f / s_lw[gid]) : 0.0f;
    float l1 = (gid + 8 < t_cnt) ? (1.0f / s_lw[gid + 8]) : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int d0 = wid * 32 + ni * 8 + tid * 2;
        if (gid < t_cnt) {
            attn_out[((t0 + gid) * N2_N_HEADS + head) * N2_HEAD_DIM + d0] = accO[ni][0] * l0;
            attn_out[((t0 + gid) * N2_N_HEADS + head) * N2_HEAD_DIM + d0 + 1] = accO[ni][1] * l0;
        }
        if (gid + 8 < t_cnt) {
            attn_out[((t0 + gid + 8) * N2_N_HEADS + head) * N2_HEAD_DIM + d0] = accO[ni][2] * l1;
            attn_out[((t0 + gid + 8) * N2_N_HEADS + head) * N2_HEAD_DIM + d0 + 1] = accO[ni][3] * l1;
        }
    }
#endif
}

extern "C" __global__ void k_attn_fp16(
    const float* q, const unsigned short* k_cache, const unsigned short* v_cache,
    const float* rpb_q, const unsigned short* rpb_proj,
    const unsigned short* sink_w, const float* h_q,
    float* attn_out, int pos0, int local_l, const int* pos0_ptr,
    int split_k, float* partial_m, float* partial_l, float* partial_o
) {
    // GQA shared K/V: gridDim = (N2_N_KV_HEADS, B, split_k), blockDim = 128 (4 warps)
    int kv_h = blockIdx.x;
    int head_base = kv_h * N2_GQA_RATIO;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int pos = (pos0_ptr ? *pos0_ptr : pos0) + t;
    int p_start = local_l ? max(0, pos - N2_SLIDING_WINDOW + 1) : 0;
    int n_ctx = pos - p_start + 1;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d_base = lane * 4;

    float q0[N2_GQA_RATIO], q1[N2_GQA_RATIO], q2[N2_GQA_RATIO], q3[N2_GQA_RATIO];
    #pragma unroll
    for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
        const float* qh = q + (t * N2_N_HEADS + (head_base + gq)) * N2_HEAD_DIM;
        q0[gq] = qh[d_base + 0]; q1[gq] = qh[d_base + 1]; q2[gq] = qh[d_base + 2]; q3[gq] = qh[d_base + 3];
    }

    __shared__ float s_rq[N2_GQA_RATIO][N2_RPB_RANK];
    __shared__ float s_sink[N2_GQA_RATIO];
    __shared__ float wsink[4];
    if (threadIdx.x < N2_RPB_RANK) {
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
            s_rq[gq][threadIdx.x] = rpb_q[(t * N2_N_HEADS + (head_base + gq)) * N2_RPB_RANK + threadIdx.x];
        }
    }

    if (sp == 0) {
        float sink_part[N2_GQA_RATIO];
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) sink_part[gq] = 0.0f;
        if (sink_w) {
            const float* hqt = h_q + t * N2_HIDDEN;
            for (int c = threadIdx.x; c < N2_HIDDEN; c += 128) {
                float hv = hqt[c];
                #pragma unroll
                for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
                    sink_part[gq] += bf16_to_f32(sink_w[(head_base + gq) * N2_HIDDEN + c]) * hv;
                }
            }
        }
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
            float sp_g = warp_sum(sink_part[gq]);
            if (lane == 0) wsink[wid] = sp_g;
            __syncthreads();
            if (threadIdx.x == 0) s_sink[gq] = wsink[0] + wsink[1] + wsink[2] + wsink[3];
            __syncthreads();
        }
    }
    __syncthreads();

    float mw[N2_GQA_RATIO], lw[N2_GQA_RATIO];
    float o0[N2_GQA_RATIO], o1[N2_GQA_RATIO], o2[N2_GQA_RATIO], o3[N2_GQA_RATIO];
    #pragma unroll
    for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
        mw[gq] = (sp == 0 && wid == 0) ? s_sink[gq] : -1e30f;
        lw[gq] = (sp == 0 && wid == 0) ? 1.0f : 0.0f;
        o0[gq] = 0.0f; o1[gq] = 0.0f; o2[gq] = 0.0f; o3[gq] = 0.0f;
    }

    int s_start = (n_ctx * sp) / split_k;
    int s_end = (n_ctx * (sp + 1)) / split_k;
    const float inv_sq = N2_INV_SQRT_HD;
    for (int idx = s_start + wid; idx < s_end; idx += 4) {
        int p = p_start + idx;
        int slot = local_l ? (p & N2_SLIDING_MASK) : p;
        const unsigned short* kh = k_cache + (slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + d_base;
        const unsigned short* vh = v_cache + (slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + d_base;
        float k0 = fp16_to_f32(kh[0]), k1 = fp16_to_f32(kh[1]), k2 = fp16_to_f32(kh[2]), k3 = fp16_to_f32(kh[3]);
        float v0 = fp16_to_f32(vh[0]), v1 = fp16_to_f32(vh[1]), v2 = fp16_to_f32(vh[2]), v3 = fp16_to_f32(vh[3]);
        int delta = pos - p;
        bool has_rpb = (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW);
        float rp_val = (has_rpb && lane < N2_RPB_RANK) ? bf16_to_f32(rpb_proj[lane * N2_SLIDING_WINDOW + delta]) : 0.0f;
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
            float dot = warp_sum(q0[gq] * k0 + q1[gq] * k1 + q2[gq] * k2 + q3[gq] * k3);
            float rpb_b = 0.0f;
            if (has_rpb) {
                float rt = (lane < N2_RPB_RANK) ? (s_rq[gq][lane] * rp_val) : 0.0f;
                rpb_b = warp_sum(rt);
            }
            float score = __shfl_sync(0xFFFFFFFFu, dot * inv_sq + rpb_b, 0);
            float m_new = fmaxf(mw[gq], score);
            float alpha = expf(mw[gq] - m_new);
            float beta = expf(score - m_new);
            o0[gq] = o0[gq] * alpha + beta * v0;
            o1[gq] = o1[gq] * alpha + beta * v1;
            o2[gq] = o2[gq] * alpha + beta * v2;
            o3[gq] = o3[gq] * alpha + beta * v3;
            lw[gq] = lw[gq] * alpha + beta;
            mw[gq] = m_new;
        }
    }

    __shared__ float sm[4], sl[4], so[4][128];
    #pragma unroll
    for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
        int head = head_base + gq;
        if (lane == 0) { sm[wid] = mw[gq]; sl[wid] = lw[gq]; }
        so[wid][d_base + 0] = o0[gq]; so[wid][d_base + 1] = o1[gq];
        so[wid][d_base + 2] = o2[gq]; so[wid][d_base + 3] = o3[gq];
        __syncthreads();
        float mg = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float a0 = expf(sm[0] - mg), a1 = expf(sm[1] - mg), a2 = expf(sm[2] - mg), a3 = expf(sm[3] - mg);
        float lg = sl[0] * a0 + sl[1] * a1 + sl[2] * a2 + sl[3] * a3;
        int d = threadIdx.x;
        float od = so[0][d] * a0 + so[1][d] * a1 + so[2][d] * a2 + so[3][d] * a3;
        if (split_k == 1) {
            attn_out[(t * N2_N_HEADS + head) * N2_HEAD_DIM + d] = od / lg;
        } else {
            int pidx = (t * N2_N_HEADS + head) * split_k + sp;
            if (d == 0) { partial_m[pidx] = mg; partial_l[pidx] = lg; }
            partial_o[pidx * N2_HEAD_DIM + d] = od;
        }
        __syncthreads();
    }
}
extern "C" __global__ void k_attn_reduce(
    const float* __restrict__ partial_m, const float* __restrict__ partial_l,
    const float* __restrict__ partial_o, float* __restrict__ attn_out, int split_k
) {
    int head = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int base = (t * N2_N_HEADS + head) * split_k;
    float m_all = -1e30f;
    for (int s = 0; s < split_k; ++s) {
        if (partial_l[base + s] > 0.0f) m_all = fmaxf(m_all, partial_m[base + s]);
    }
    float l_all = 0.0f, o_all = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        float ls = partial_l[base + s];
        if (ls > 0.0f) {
            float a = expf(partial_m[base + s] - m_all);
            l_all += ls * a;
            o_all += partial_o[(base + s) * N2_HEAD_DIM + d] * a;
        }
    }
    attn_out[(t * N2_N_HEADS + head) * N2_HEAD_DIM + d] = o_all / l_all;
}

// Pascal (sm_61) FlashAttention-style FP32 prefill attention kernels (BQ=32, BK=32, 8 warps = 256 threads).
// Pure FP32 math (no __hfma2/half2 arithmetic, no mma/wmma). Single reused sKV buffer with register-prefetched V.
template <int KV_MODE>
__device__ __forceinline__ void attn_prefill_f32_impl(
    const float* __restrict__ q,
    const void* __restrict__ k_raw, const unsigned short* __restrict__ k_sc,
    const void* __restrict__ v_raw, const unsigned short* __restrict__ v_sc,
    const float* __restrict__ rpb_q, const unsigned short* __restrict__ rpb_proj,
    const unsigned short* __restrict__ sink_w, const float* __restrict__ h_q,
    float* __restrict__ attn_out, int pos0_val, int local_l, int B, const int* pos0_ptr
) {
    // grid: (24, (B + 31) / 32, 1), block: 256 (8 warps, 4 query rows/warp)
    const int pos0 = pos0_ptr ? *pos0_ptr : pos0_val;
    const int head = blockIdx.x;
    const int t0 = blockIdx.y * 32;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 32) t_cnt = 32;
    const int kv_h = head / N2_GQA_RATIO;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r_pair = lane >> 4; // 0 -> rows wid*4+{0,1}, 1 -> rows wid*4+{2,3}
    const int kp = lane & 15;     // 0..15 -> keys p0+kp and p0+kp+16
    const int r0 = wid * 4 + r_pair * 2;
    const int r1 = r0 + 1;

    __shared__ __align__(16) float sQ[32][128];   // 16.0 KiB
    __shared__ __align__(16) float sKV[32][132];  // 16.5 KiB (reused for K then V; stride 132 = 33 float4s)
    __shared__ float sRQ[32][N2_RPB_RANK];                 //  2.0 KiB
    __shared__ float sRPB[N2_RPB_RANK][64];                //  4.0 KiB (tile slice of rpb_proj)

    // Load Q[32][128] via float4
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = s * 256 + tid;
        int qt = idx >> 5;
        int d4 = idx & 31;
        float4 qv = (qt < t_cnt)
            ? *((const float4*)(q + ((size_t)(t0 + qt) * N2_N_HEADS + head) * N2_HEAD_DIM + d4 * 4))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *((float4*)&sQ[qt][d4 * 4]) = qv;
    }
    // Load rpb_q[32][16]
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int idx = s * 256 + tid;
        int qt = idx >> 4;
        int l = idx & 15;
        sRQ[qt][l] = (qt < t_cnt) ? rpb_q[((size_t)(t0 + qt) * N2_N_HEADS + head) * N2_RPB_RANK + l] : 0.0f;
    }

    // Compute per-row sink logit strictly in registers (no shared memory needed)
    float m0 = -1e30f, l0 = 1.0f, m1 = -1e30f, l1 = 1.0f;
    {
        float sp0 = 0.0f, sp1 = 0.0f;
        if (sink_w && r0 < t_cnt) {
            const unsigned short* sw = sink_w + head * N2_HIDDEN;
            const float* hq0 = h_q + (size_t)(t0 + r0) * N2_HIDDEN;
            if (r1 < t_cnt) {
                const float* hq1 = h_q + (size_t)(t0 + r1) * N2_HIDDEN;
                for (int c = kp; c < N2_HIDDEN; c += 16) {
                    float w = bf16_to_f32(sw[c]);
                    sp0 += w * hq0[c];
                    sp1 += w * hq1[c];
                }
            } else {
                for (int c = kp; c < N2_HIDDEN; c += 16) {
                    sp0 += bf16_to_f32(sw[c]) * hq0[c];
                }
            }
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            sp0 += __shfl_xor_sync(0xFFFFFFFFu, sp0, off);
            sp1 += __shfl_xor_sync(0xFFFFFFFFu, sp1, off);
        }
        if (r0 < t_cnt) m0 = sp0;
        if (r1 < t_cnt) m1 = sp1;
    }
    __syncthreads();

    float4 accO0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 accO1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 accO2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 accO3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int p_min = local_l ? max(0, (pos0 + t0) - N2_SLIDING_WINDOW + 1) : 0;
    const int p_max = pos0 + t0 + t_cnt - 1;
    const int pos_r0 = pos0 + t0 + r0;
    const int pos_r1 = pos0 + t0 + r1;
    const float inv_sq = N2_INV_SQRT_HD;
    const float4* q0p = (const float4*)sQ[r0];
    const float4* q1p = (const float4*)sQ[r1];
    const float4* k0p = (const float4*)sKV[kp];
    const float4* k1p = (const float4*)sKV[kp + 16];

    for (int p0 = p_min; p0 <= p_max; p0 += 32) {
        int k_lim = p_max - p0 + 1;
        if (k_lim > 32) k_lim = 32;

        // Prefetch compact V into registers while loading & dequantizing K into sKV
        uint4 v_fp16_0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v_fp16_1 = make_uint4(0u, 0u, 0u, 0u);
        uint2 v_q4 = make_uint2(0u, 0u);
        uint4 v_q8 = make_uint4(0u, 0u, 0u, 0u);
        float sv_reg = 0.0f;

        if (KV_MODE == 0) {
            const unsigned short* k_ptr = (const unsigned short*)k_raw;
            const unsigned short* v_ptr = (const unsigned short*)v_raw;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 256 + tid;
                int kt = idx >> 4;
                int d8 = (idx & 15) * 8;
                int p = p0 + kt;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (p <= p_max) {
                    int slot = local_l ? (p & N2_SLIDING_MASK) : p;
                    size_t off = ((size_t)slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + d8;
                    kv = *((const uint4*)(k_ptr + off));
                    vv = *((const uint4*)(v_ptr + off));
                }
                if (s == 0) v_fp16_0 = vv; else v_fp16_1 = vv;
                *((float4*)&sKV[kt][d8]) = make_float4(
                    fp16_to_f32((unsigned short)(kv.x & 0xFFFFu)),
                    fp16_to_f32((unsigned short)(kv.x >> 16)),
                    fp16_to_f32((unsigned short)(kv.y & 0xFFFFu)),
                    fp16_to_f32((unsigned short)(kv.y >> 16)));
                *((float4*)&sKV[kt][d8 + 4]) = make_float4(
                    fp16_to_f32((unsigned short)(kv.z & 0xFFFFu)),
                    fp16_to_f32((unsigned short)(kv.z >> 16)),
                    fp16_to_f32((unsigned short)(kv.w & 0xFFFFu)),
                    fp16_to_f32((unsigned short)(kv.w >> 16)));
            }
        } else if (KV_MODE == 1) {
            const unsigned char* k_ptr = (const unsigned char*)k_raw;
            const unsigned char* v_ptr = (const unsigned char*)v_raw;
            int kt = tid >> 3;
            int tc = tid & 7;
            int d16 = tc * 16;
            int b8 = tc * 8;
            int g = tc >> 1;
            int p = p0 + kt;
            uint2 kv = make_uint2(0u, 0u);
            float sk = 0.0f;
            if (p <= p_max) {
                int slot = local_l ? (p & N2_SLIDING_MASK) : p;
                size_t hs = (size_t)slot * N2_N_KV_HEADS + kv_h;
                sk = fp16_to_f32(k_sc[hs * 4 + g]);
                sv_reg = fp16_to_f32(v_sc[hs * 4 + g]);
                kv = *((const uint2*)(k_ptr + hs * 64 + b8));
                v_q4 = *((const uint2*)(v_ptr + hs * 64 + b8));
            }
            unsigned int u0 = kv.x, u1 = kv.y;
            *((float4*)&sKV[kt][d16 + 0]) = make_float4(
                (float)((int)(u0 & 15u) - 8) * sk,
                (float)((int)((u0 >> 4) & 15u) - 8) * sk,
                (float)((int)((u0 >> 8) & 15u) - 8) * sk,
                (float)((int)((u0 >> 12) & 15u) - 8) * sk);
            *((float4*)&sKV[kt][d16 + 4]) = make_float4(
                (float)((int)((u0 >> 16) & 15u) - 8) * sk,
                (float)((int)((u0 >> 20) & 15u) - 8) * sk,
                (float)((int)((u0 >> 24) & 15u) - 8) * sk,
                (float)((int)(u0 >> 28) - 8) * sk);
            *((float4*)&sKV[kt][d16 + 8]) = make_float4(
                (float)((int)(u1 & 15u) - 8) * sk,
                (float)((int)((u1 >> 4) & 15u) - 8) * sk,
                (float)((int)((u1 >> 8) & 15u) - 8) * sk,
                (float)((int)((u1 >> 12) & 15u) - 8) * sk);
            *((float4*)&sKV[kt][d16 + 12]) = make_float4(
                (float)((int)((u1 >> 16) & 15u) - 8) * sk,
                (float)((int)((u1 >> 20) & 15u) - 8) * sk,
                (float)((int)((u1 >> 24) & 15u) - 8) * sk,
                (float)((int)(u1 >> 28) - 8) * sk);
        } else {
            const signed char* k_ptr = (const signed char*)k_raw;
            const signed char* v_ptr = (const signed char*)v_raw;
            int kt = tid >> 3;
            int tc = tid & 7;
            int d16 = tc * 16;
            int g = tc >> 1;
            int p = p0 + kt;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            float sk = 0.0f;
            if (p <= p_max) {
                int slot = local_l ? (p & N2_SLIDING_MASK) : p;
                size_t hs = (size_t)slot * N2_N_KV_HEADS + kv_h;
                sk = fp16_to_f32(k_sc[hs * 4 + g]);
                sv_reg = fp16_to_f32(v_sc[hs * 4 + g]);
                kv = *((const uint4*)(k_ptr + hs * N2_HEAD_DIM + d16));
                v_q8 = *((const uint4*)(v_ptr + hs * N2_HEAD_DIM + d16));
            }
            unsigned int u0 = kv.x, u1 = kv.y, u2 = kv.z, u3 = kv.w;
            *((float4*)&sKV[kt][d16 + 0]) = make_float4(
                (float)(signed char)(u0 & 255u) * sk,
                (float)(signed char)((u0 >> 8) & 255u) * sk,
                (float)(signed char)((u0 >> 16) & 255u) * sk,
                (float)(signed char)(u0 >> 24) * sk);
            *((float4*)&sKV[kt][d16 + 4]) = make_float4(
                (float)(signed char)(u1 & 255u) * sk,
                (float)(signed char)((u1 >> 8) & 255u) * sk,
                (float)(signed char)((u1 >> 16) & 255u) * sk,
                (float)(signed char)(u1 >> 24) * sk);
            *((float4*)&sKV[kt][d16 + 8]) = make_float4(
                (float)(signed char)(u2 & 255u) * sk,
                (float)(signed char)((u2 >> 8) & 255u) * sk,
                (float)(signed char)((u2 >> 16) & 255u) * sk,
                (float)(signed char)(u2 >> 24) * sk);
            *((float4*)&sKV[kt][d16 + 12]) = make_float4(
                (float)(signed char)(u3 & 255u) * sk,
                (float)(signed char)((u3 >> 8) & 255u) * sk,
                (float)(signed char)((u3 >> 16) & 255u) * sk,
                (float)(signed char)(u3 >> 24) * sk);
        }

        // Load tile slice of rpb_proj[16][rpb_base..rpb_end] into sRPB (skip whole tile if delta outside [0, 1023])
        int d_lo = (pos0 + t0) - (p0 + 31);
        int d_hi = (pos0 + t0 + t_cnt - 1) - p0;
        bool has_rpb = (rpb_proj != nullptr && d_hi >= 0 && d_lo < N2_SLIDING_WINDOW);
        int rpb_base = 0;
        if (has_rpb) {
            rpb_base = (d_lo > 0) ? d_lo : 0;
            int rpb_end = (d_hi < N2_SLIDING_MASK) ? d_hi : N2_SLIDING_MASK;
            int rpb_len = rpb_end - rpb_base + 1;
            int total = N2_RPB_RANK * rpb_len;
            for (int idx = tid; idx < total; idx += 256) {
                int l = idx / rpb_len;
                int j = idx - l * rpb_len;
                sRPB[l][j] = bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + rpb_base + j]);
            }
        }
        __syncthreads();

        // Phase 1: S[2][2] per thread = Q[r0,r1] * K[kp, kp+16]^T (2x2 register micro-tile, float4 loads)
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        #pragma unroll 8
        for (int d4 = 0; d4 < 32; ++d4) {
            float4 q0 = q0p[d4];
            float4 q1 = q1p[d4];
            float4 k0 = k0p[d4];
            float4 k1 = k1p[d4];
            s00 += q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w;
            s01 += q0.x * k1.x + q0.y * k1.y + q0.z * k1.z + q0.w * k1.w;
            s10 += q1.x * k0.x + q1.y * k0.y + q1.z * k0.z + q1.w * k0.w;
            s11 += q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w;
        }

        // Apply scale + RPB + causal / sliding-window mask
        float sc00 = -1e30f, sc01 = -1e30f, sc10 = -1e30f, sc11 = -1e30f;
        int pk0 = p0 + kp;
        int pk1 = pk0 + 16;
        if (r0 < t_cnt) {
            int del0 = pos_r0 - pk0;
            if (pk0 <= pos_r0 && (!local_l || del0 < N2_SLIDING_WINDOW)) {
                float rb = 0.0f;
                if (has_rpb && del0 >= 0 && del0 < N2_SLIDING_WINDOW) {
                    int off = del0 - rpb_base;
                    #pragma unroll
                    for (int l = 0; l < N2_RPB_RANK; ++l) rb += sRQ[r0][l] * sRPB[l][off];
                }
                sc00 = s00 * inv_sq + rb;
            }
            int del1 = pos_r0 - pk1;
            if (pk1 <= pos_r0 && (!local_l || del1 < N2_SLIDING_WINDOW)) {
                float rb = 0.0f;
                if (has_rpb && del1 >= 0 && del1 < N2_SLIDING_WINDOW) {
                    int off = del1 - rpb_base;
                    #pragma unroll
                    for (int l = 0; l < N2_RPB_RANK; ++l) rb += sRQ[r0][l] * sRPB[l][off];
                }
                sc01 = s01 * inv_sq + rb;
            }
        }
        if (r1 < t_cnt) {
            int del0 = pos_r1 - pk0;
            if (pk0 <= pos_r1 && (!local_l || del0 < N2_SLIDING_WINDOW)) {
                float rb = 0.0f;
                if (has_rpb && del0 >= 0 && del0 < N2_SLIDING_WINDOW) {
                    int off = del0 - rpb_base;
                    #pragma unroll
                    for (int l = 0; l < N2_RPB_RANK; ++l) rb += sRQ[r1][l] * sRPB[l][off];
                }
                sc10 = s10 * inv_sq + rb;
            }
            int del1 = pos_r1 - pk1;
            if (pk1 <= pos_r1 && (!local_l || del1 < N2_SLIDING_WINDOW)) {
                float rb = 0.0f;
                if (has_rpb && del1 >= 0 && del1 < N2_SLIDING_WINDOW) {
                    int off = del1 - rpb_base;
                    #pragma unroll
                    for (int l = 0; l < N2_RPB_RANK; ++l) rb += sRQ[r1][l] * sRPB[l][off];
                }
                sc11 = s11 * inv_sq + rb;
            }
        }

        // Online softmax strictly in registers across each 16-lane half-warp
        float rmax0 = fmaxf(sc00, sc01);
        float rmax1 = fmaxf(sc10, sc11);
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, off));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, off));
        }
        float m_new0 = fmaxf(m0, rmax0);
        float m_new1 = fmaxf(m1, rmax1);
        float alpha0 = expf(m0 - m_new0);
        float alpha1 = expf(m1 - m_new1);
        float p00 = (sc00 > -1e29f) ? expf(sc00 - m_new0) : 0.0f;
        float p01 = (sc01 > -1e29f) ? expf(sc01 - m_new0) : 0.0f;
        float p10 = (sc10 > -1e29f) ? expf(sc10 - m_new1) : 0.0f;
        float p11 = (sc11 > -1e29f) ? expf(sc11 - m_new1) : 0.0f;
        float rsum0 = p00 + p01;
        float rsum1 = p10 + p11;
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, off);
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, off);
        }
        m0 = m_new0; l0 = l0 * alpha0 + rsum0;
        m1 = m_new1; l1 = l1 * alpha1 + rsum1;

        // Rescale O accumulators before barrier while values are hot
        float a0 = __shfl_sync(0xFFFFFFFFu, alpha0, 0);
        float a1 = __shfl_sync(0xFFFFFFFFu, alpha1, 0);
        float a2 = __shfl_sync(0xFFFFFFFFu, alpha0, 16);
        float a3 = __shfl_sync(0xFFFFFFFFu, alpha1, 16);
        accO0.x *= a0; accO0.y *= a0; accO0.z *= a0; accO0.w *= a0;
        accO1.x *= a1; accO1.y *= a1; accO1.z *= a1; accO1.w *= a1;
        accO2.x *= a2; accO2.y *= a2; accO2.z *= a2; accO2.w *= a2;
        accO3.x *= a3; accO3.y *= a3; accO3.z *= a3; accO3.w *= a3;

        __syncthreads();

        // Unpack prefetched V from registers into reused sKV
        if (KV_MODE == 0) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 256 + tid;
                int kt = idx >> 4;
                int d8 = (idx & 15) * 8;
                uint4 vv = (s == 0) ? v_fp16_0 : v_fp16_1;
                *((float4*)&sKV[kt][d8]) = make_float4(
                    fp16_to_f32((unsigned short)(vv.x & 0xFFFFu)),
                    fp16_to_f32((unsigned short)(vv.x >> 16)),
                    fp16_to_f32((unsigned short)(vv.y & 0xFFFFu)),
                    fp16_to_f32((unsigned short)(vv.y >> 16)));
                *((float4*)&sKV[kt][d8 + 4]) = make_float4(
                    fp16_to_f32((unsigned short)(vv.z & 0xFFFFu)),
                    fp16_to_f32((unsigned short)(vv.z >> 16)),
                    fp16_to_f32((unsigned short)(vv.w & 0xFFFFu)),
                    fp16_to_f32((unsigned short)(vv.w >> 16)));
            }
        } else if (KV_MODE == 1) {
            int kt = tid >> 3;
            int d16 = (tid & 7) * 16;
            unsigned int u0 = v_q4.x, u1 = v_q4.y;
            float sv = sv_reg;
            *((float4*)&sKV[kt][d16 + 0]) = make_float4(
                (float)((int)(u0 & 15u) - 8) * sv,
                (float)((int)((u0 >> 4) & 15u) - 8) * sv,
                (float)((int)((u0 >> 8) & 15u) - 8) * sv,
                (float)((int)((u0 >> 12) & 15u) - 8) * sv);
            *((float4*)&sKV[kt][d16 + 4]) = make_float4(
                (float)((int)((u0 >> 16) & 15u) - 8) * sv,
                (float)((int)((u0 >> 20) & 15u) - 8) * sv,
                (float)((int)((u0 >> 24) & 15u) - 8) * sv,
                (float)((int)(u0 >> 28) - 8) * sv);
            *((float4*)&sKV[kt][d16 + 8]) = make_float4(
                (float)((int)(u1 & 15u) - 8) * sv,
                (float)((int)((u1 >> 4) & 15u) - 8) * sv,
                (float)((int)((u1 >> 8) & 15u) - 8) * sv,
                (float)((int)((u1 >> 12) & 15u) - 8) * sv);
            *((float4*)&sKV[kt][d16 + 12]) = make_float4(
                (float)((int)((u1 >> 16) & 15u) - 8) * sv,
                (float)((int)((u1 >> 20) & 15u) - 8) * sv,
                (float)((int)((u1 >> 24) & 15u) - 8) * sv,
                (float)((int)(u1 >> 28) - 8) * sv);
        } else {
            int kt = tid >> 3;
            int d16 = (tid & 7) * 16;
            unsigned int u0 = v_q8.x, u1 = v_q8.y, u2 = v_q8.z, u3 = v_q8.w;
            float sv = sv_reg;
            *((float4*)&sKV[kt][d16 + 0]) = make_float4(
                (float)(signed char)(u0 & 255u) * sv,
                (float)(signed char)((u0 >> 8) & 255u) * sv,
                (float)(signed char)((u0 >> 16) & 255u) * sv,
                (float)(signed char)(u0 >> 24) * sv);
            *((float4*)&sKV[kt][d16 + 4]) = make_float4(
                (float)(signed char)(u1 & 255u) * sv,
                (float)(signed char)((u1 >> 8) & 255u) * sv,
                (float)(signed char)((u1 >> 16) & 255u) * sv,
                (float)(signed char)(u1 >> 24) * sv);
            *((float4*)&sKV[kt][d16 + 8]) = make_float4(
                (float)(signed char)(u2 & 255u) * sv,
                (float)(signed char)((u2 >> 8) & 255u) * sv,
                (float)(signed char)((u2 >> 16) & 255u) * sv,
                (float)(signed char)(u2 >> 24) * sv);
            *((float4*)&sKV[kt][d16 + 12]) = make_float4(
                (float)(signed char)(u3 & 255u) * sv,
                (float)(signed char)((u3 >> 8) & 255u) * sv,
                (float)(signed char)((u3 >> 16) & 255u) * sv,
                (float)(signed char)(u3 >> 24) * sv);
        }
        __syncthreads();

        // Phase 2: O[4 rows][4 dims] += P * V (each lane broadcasts P via __shfl_sync, 1 float4 load of V -> 16 FMAs)
        int d4_col = lane * 4;
        int k_hi0 = (k_lim < 16) ? k_lim : 16;
        for (int k = 0; k < k_hi0; ++k) {
            float4 vk = *((const float4*)&sKV[k][d4_col]);
            float pr0 = __shfl_sync(0xFFFFFFFFu, p00, k);
            float pr1 = __shfl_sync(0xFFFFFFFFu, p10, k);
            float pr2 = __shfl_sync(0xFFFFFFFFu, p00, k + 16);
            float pr3 = __shfl_sync(0xFFFFFFFFu, p10, k + 16);
            accO0.x += pr0 * vk.x; accO0.y += pr0 * vk.y; accO0.z += pr0 * vk.z; accO0.w += pr0 * vk.w;
            accO1.x += pr1 * vk.x; accO1.y += pr1 * vk.y; accO1.z += pr1 * vk.z; accO1.w += pr1 * vk.w;
            accO2.x += pr2 * vk.x; accO2.y += pr2 * vk.y; accO2.z += pr2 * vk.z; accO2.w += pr2 * vk.w;
            accO3.x += pr3 * vk.x; accO3.y += pr3 * vk.y; accO3.z += pr3 * vk.z; accO3.w += pr3 * vk.w;
        }
        for (int k = 16; k < k_lim; ++k) {
            float4 vk = *((const float4*)&sKV[k][d4_col]);
            int kk = k - 16;
            float pr0 = __shfl_sync(0xFFFFFFFFu, p01, kk);
            float pr1 = __shfl_sync(0xFFFFFFFFu, p11, kk);
            float pr2 = __shfl_sync(0xFFFFFFFFu, p01, kk + 16);
            float pr3 = __shfl_sync(0xFFFFFFFFu, p11, kk + 16);
            accO0.x += pr0 * vk.x; accO0.y += pr0 * vk.y; accO0.z += pr0 * vk.z; accO0.w += pr0 * vk.w;
            accO1.x += pr1 * vk.x; accO1.y += pr1 * vk.y; accO1.z += pr1 * vk.z; accO1.w += pr1 * vk.w;
            accO2.x += pr2 * vk.x; accO2.y += pr2 * vk.y; accO2.z += pr2 * vk.z; accO2.w += pr2 * vk.w;
            accO3.x += pr3 * vk.x; accO3.y += pr3 * vk.y; accO3.z += pr3 * vk.z; accO3.w += pr3 * vk.w;
        }
        __syncthreads();
    }

    // Write normalized outputs via coalesced float4 stores
    float inv0 = 1.0f / __shfl_sync(0xFFFFFFFFu, l0, 0);
    float inv1 = 1.0f / __shfl_sync(0xFFFFFFFFu, l1, 0);
    float inv2 = 1.0f / __shfl_sync(0xFFFFFFFFu, l0, 16);
    float inv3 = 1.0f / __shfl_sync(0xFFFFFFFFu, l1, 16);
    int wr = wid * 4;
    int d4_col = lane * 4;
    if (wr + 0 < t_cnt) *((float4*)(attn_out + ((size_t)(t0 + wr + 0) * N2_N_HEADS + head) * N2_HEAD_DIM + d4_col)) = make_float4(accO0.x * inv0, accO0.y * inv0, accO0.z * inv0, accO0.w * inv0);
    if (wr + 1 < t_cnt) *((float4*)(attn_out + ((size_t)(t0 + wr + 1) * N2_N_HEADS + head) * N2_HEAD_DIM + d4_col)) = make_float4(accO1.x * inv1, accO1.y * inv1, accO1.z * inv1, accO1.w * inv1);
    if (wr + 2 < t_cnt) *((float4*)(attn_out + ((size_t)(t0 + wr + 2) * N2_N_HEADS + head) * N2_HEAD_DIM + d4_col)) = make_float4(accO2.x * inv2, accO2.y * inv2, accO2.z * inv2, accO2.w * inv2);
    if (wr + 3 < t_cnt) *((float4*)(attn_out + ((size_t)(t0 + wr + 3) * N2_N_HEADS + head) * N2_HEAD_DIM + d4_col)) = make_float4(accO3.x * inv3, accO3.y * inv3, accO3.z * inv3, accO3.w * inv3);
}

extern "C" __global__ __launch_bounds__(256, 2) void k_attn_prefill_f32_fp16(
    const float* __restrict__ q, const unsigned short* __restrict__ k_cache, const unsigned short* __restrict__ v_cache,
    const float* __restrict__ rpb_q, const unsigned short* __restrict__ rpb_proj,
    const unsigned short* __restrict__ sink_w, const float* __restrict__ h_q,
    float* __restrict__ attn_out, int pos0_val, int local_l, int B, const int* pos0_ptr
) {
    attn_prefill_f32_impl<0>(q, k_cache, nullptr, v_cache, nullptr, rpb_q, rpb_proj, sink_w, h_q, attn_out, pos0_val, local_l, B, pos0_ptr);
}

extern "C" __global__ __launch_bounds__(256, 2) void k_attn_prefill_f32_q4(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_q4, const unsigned short* __restrict__ k_sc,
    const unsigned char* __restrict__ v_q4, const unsigned short* __restrict__ v_sc,
    const float* __restrict__ rpb_q, const unsigned short* __restrict__ rpb_proj,
    const unsigned short* __restrict__ sink_w, const float* __restrict__ h_q,
    float* __restrict__ attn_out, int pos0_val, int local_l, int B, const int* pos0_ptr
) {
    attn_prefill_f32_impl<1>(q, k_q4, k_sc, v_q4, v_sc, rpb_q, rpb_proj, sink_w, h_q, attn_out, pos0_val, local_l, B, pos0_ptr);
}

extern "C" __global__ __launch_bounds__(256, 2) void k_attn_prefill_f32_q8(
    const float* __restrict__ q,
    const signed char* __restrict__ k_q8, const unsigned short* __restrict__ k_sc,
    const signed char* __restrict__ v_q8, const unsigned short* __restrict__ v_sc,
    const float* __restrict__ rpb_q, const unsigned short* __restrict__ rpb_proj,
    const unsigned short* __restrict__ sink_w, const float* __restrict__ h_q,
    float* __restrict__ attn_out, int pos0_val, int local_l, int B, const int* pos0_ptr
) {
    attn_prefill_f32_impl<2>(q, k_q8, k_sc, v_q8, v_sc, rpb_q, rpb_proj, sink_w, h_q, attn_out, pos0_val, local_l, B, pos0_ptr);
}

extern "C" __global__ void k_attn_prefill_mma_q4(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_q4, const unsigned short* __restrict__ k_sc,
    const unsigned char* __restrict__ v_q4, const unsigned short* __restrict__ v_sc,
    const float* __restrict__ rpb_q, const unsigned short* __restrict__ rpb_proj,
    const unsigned short* __restrict__ sink_w, const float* __restrict__ h_q,
    float* __restrict__ attn_out, int pos0_val, int local_l, int B, const int* pos0_ptr
) {
#if __CUDA_ARCH__ >= 750
    int pos0 = pos0_ptr ? *pos0_ptr : pos0_val;
    int head = blockIdx.x;
    int t0 = blockIdx.y * 16;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 16) t_cnt = 16;
    int kv_h = head / N2_GQA_RATIO;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;

    __shared__ unsigned int sQ[16][68];
    __shared__ unsigned int sK[16][68];
    __shared__ unsigned short sV[16][136];
    __shared__ float sRQ[16][N2_RPB_RANK];
    __shared__ float sS[16][16];
    __shared__ unsigned int sP[16][8];
    __shared__ float s_mw[16], s_lw[16], s_alpha[16];

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 6;
        int d2 = idx & 63;
        if (qt < t_cnt) {
            const float2 qv = *((const float2*)(q + ((t0 + qt) * N2_N_HEADS + head) * N2_HEAD_DIM + d2 * 2));
            sQ[qt][d2] = f32x2_to_f16x2(qv.x, qv.y);
        } else {
            sQ[qt][d2] = 0u;
        }
    }
    for (int s = 0; s < 2; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 4;
        int l = idx & 15;
        sRQ[qt][l] = (qt < t_cnt) ? rpb_q[((t0 + qt) * N2_N_HEADS + head) * N2_RPB_RANK + l] : 0.0f;
    }
    for (int qt = wid; qt < t_cnt; qt += 4) {
        float sp = 0.0f;
        if (sink_w) {
            const unsigned short* sw = sink_w + head * N2_HIDDEN;
            const float* hqt = h_q + (t0 + qt) * N2_HIDDEN;
            for (int c = lane; c < N2_HIDDEN; c += 32) sp += bf16_to_f32(sw[c]) * hqt[c];
        }
        sp = warp_sum(sp);
        if (lane == 0) { s_mw[qt] = sp; s_lw[qt] = 1.0f; }
    }
    if (threadIdx.x < 16 && threadIdx.x >= t_cnt) {
        s_mw[threadIdx.x] = -1e30f;
        s_lw[threadIdx.x] = 1.0f;
    }
    __syncthreads();

    float accO[4][4] = {};
    int p_min = local_l ? max(0, (pos0 + t0) - N2_SLIDING_WINDOW + 1) : 0;
    int p_max = pos0 + t0 + t_cnt - 1;
    const float inv_sq = N2_INV_SQRT_HD;

    for (int p0 = p_min; p0 <= p_max; p0 += 16) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 128 + threadIdx.x;
            int kt = idx >> 6;
            int d2 = idx & 63;
            int p = p0 + kt;
            if (p <= p_max) {
                int slot = local_l ? (p & N2_SLIDING_MASK) : p;
                int hs = slot * N2_N_KV_HEADS + kv_h;
                int g = d2 >> 4;
                float sk = fp16_to_f32(k_sc[hs * 4 + g]);
                float sv = fp16_to_f32(v_sc[hs * 4 + g]);
                unsigned char bk = k_q4[hs * 64 + d2];
                unsigned char bv = v_q4[hs * 64 + d2];
                sK[kt][d2] = f32x2_to_f16x2((float)((int)(bk & 15u) - 8) * sk, (float)((int)(bk >> 4) - 8) * sk);
                *((unsigned int*)(&sV[kt][d2 * 2])) = f32x2_to_f16x2((float)((int)(bv & 15u) - 8) * sv, (float)((int)(bv >> 4) - 8) * sv);
            } else {
                sK[kt][d2] = 0u;
                *((unsigned int*)(&sV[kt][d2 * 2])) = 0u;
            }
        }
        __syncthreads();

        if (wid < 2) {
            float accS[4] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int k8 = kk * 8;
                unsigned int a0 = sQ[gid][k8 + tid];
                unsigned int a1 = sQ[gid + 8][k8 + tid];
                unsigned int a2 = sQ[gid][k8 + tid + 4];
                unsigned int a3 = sQ[gid + 8][k8 + tid + 4];
                int c0 = wid * 8 + gid;
                unsigned int b0 = sK[c0][k8 + tid];
                unsigned int b1 = sK[c0][k8 + tid + 4];
                mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
            }
            int c0 = wid * 8 + tid * 2;
            sS[gid][c0] = accS[0];
            sS[gid][c0 + 1] = accS[1];
            sS[gid + 8][c0] = accS[2];
            sS[gid + 8][c0 + 1] = accS[3];
        }
        __syncthreads();

        for (int r = wid; r < t_cnt; r += 4) {
            int pos = pos0 + t0 + r;
            float sc = -1e30f;
            if (lane < 16) {
                int p = p0 + lane;
                int delta = pos - p;
                if (p <= pos && (!local_l || delta < N2_SLIDING_WINDOW)) {
                    float rpb_b = 0.0f;
                    if (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW) {
                        for (int l = 0; l < N2_RPB_RANK; ++l) rpb_b += sRQ[r][l] * bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + delta]);
                    }
                    sc = sS[r][lane] * inv_sq + rpb_b;
                }
            }
            float rmax = sc;
            for (int off = 8; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            rmax = __shfl_sync(0xFFFFFFFFu, rmax, 0);

            float m_old = s_mw[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = expf(m_old - m_new);
            float w = (lane < 16 && sc > -1e29f) ? expf(sc - m_new) : 0.0f;
            float rsum = w;
            for (int off = 8; off >= 1; off >>= 1) rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
            rsum = __shfl_sync(0xFFFFFFFFu, rsum, 0);

            if (lane == 0) {
                s_mw[r] = m_new;
                s_lw[r] = s_lw[r] * alpha + rsum;
                s_alpha[r] = alpha;
            }
            float w0 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2);
            float w1 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2 + 1);
            if (lane < 8) {
                sP[r][lane] = f32x2_to_f16x2(w0, w1);
            }
        }
        __syncthreads();

        float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
        float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
        unsigned int a0 = sP[gid][tid];
        unsigned int a1 = sP[gid + 8][tid];
        unsigned int a2 = sP[gid][tid + 4];
        unsigned int a3 = sP[gid + 8][tid + 4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            accO[ni][0] *= ag0; accO[ni][1] *= ag0;
            accO[ni][2] *= ag1; accO[ni][3] *= ag1;
            int d = wid * 32 + ni * 8 + gid;
            int k0 = tid * 2;
            unsigned int b0 = (unsigned int)sV[k0][d] | ((unsigned int)sV[k0 + 1][d] << 16);
            unsigned int b1 = (unsigned int)sV[k0 + 8][d] | ((unsigned int)sV[k0 + 9][d] << 16);
            mma_m16n8k16_f16(accO[ni][0], accO[ni][1], accO[ni][2], accO[ni][3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    float l0 = (gid < t_cnt) ? (1.0f / s_lw[gid]) : 0.0f;
    float l1 = (gid + 8 < t_cnt) ? (1.0f / s_lw[gid + 8]) : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int d0 = wid * 32 + ni * 8 + tid * 2;
        if (gid < t_cnt) {
            attn_out[((t0 + gid) * N2_N_HEADS + head) * N2_HEAD_DIM + d0] = accO[ni][0] * l0;
            attn_out[((t0 + gid) * N2_N_HEADS + head) * N2_HEAD_DIM + d0 + 1] = accO[ni][1] * l0;
        }
        if (gid + 8 < t_cnt) {
            attn_out[((t0 + gid + 8) * N2_N_HEADS + head) * N2_HEAD_DIM + d0] = accO[ni][2] * l1;
            attn_out[((t0 + gid + 8) * N2_N_HEADS + head) * N2_HEAD_DIM + d0 + 1] = accO[ni][3] * l1;
        }
    }
#endif
}

extern "C" __global__ void k_attn_q4(
    const float* q,
    const unsigned char* k_q4, const unsigned short* k_sc,
    const unsigned char* v_q4, const unsigned short* v_sc,
    const float* rpb_q, const unsigned short* rpb_proj,
    const unsigned short* sink_w, const float* h_q,
    float* attn_out, int pos0, int local_l, const int* pos0_ptr,
    int split_k, float* partial_m, float* partial_l, float* partial_o
) {
    // GQA shared K/V: gridDim = (N2_N_KV_HEADS, B, split_k), blockDim = 128 (4 warps)
    int kv_h = blockIdx.x;
    int head_base = kv_h * N2_GQA_RATIO;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int pos = (pos0_ptr ? *pos0_ptr : pos0) + t;
    int p_start = local_l ? max(0, pos - N2_SLIDING_WINDOW + 1) : 0;
    int n_ctx = pos - p_start + 1;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d_base = lane * 4;
    int g = lane >> 3;

    float q0[N2_GQA_RATIO], q1[N2_GQA_RATIO], q2[N2_GQA_RATIO], q3[N2_GQA_RATIO];
    #pragma unroll
    for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
        const float* qh = q + (t * N2_N_HEADS + (head_base + gq)) * N2_HEAD_DIM;
        q0[gq] = qh[d_base + 0]; q1[gq] = qh[d_base + 1]; q2[gq] = qh[d_base + 2]; q3[gq] = qh[d_base + 3];
    }

    __shared__ float s_rq[N2_GQA_RATIO][N2_RPB_RANK];
    __shared__ float s_sink[N2_GQA_RATIO];
    __shared__ float wsink[4];
    if (threadIdx.x < N2_RPB_RANK) {
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
            s_rq[gq][threadIdx.x] = rpb_q[(t * N2_N_HEADS + (head_base + gq)) * N2_RPB_RANK + threadIdx.x];
        }
    }

    if (sp == 0) {
        float sink_part[N2_GQA_RATIO];
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) sink_part[gq] = 0.0f;
        if (sink_w) {
            const float* hqt = h_q + t * N2_HIDDEN;
            for (int c = threadIdx.x; c < N2_HIDDEN; c += 128) {
                float hv = hqt[c];
                #pragma unroll
                for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
                    sink_part[gq] += bf16_to_f32(sink_w[(head_base + gq) * N2_HIDDEN + c]) * hv;
                }
            }
        }
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
            float sp_g = warp_sum(sink_part[gq]);
            if (lane == 0) wsink[wid] = sp_g;
            __syncthreads();
            if (threadIdx.x == 0) s_sink[gq] = wsink[0] + wsink[1] + wsink[2] + wsink[3];
            __syncthreads();
        }
    }
    __syncthreads();

    float mw[N2_GQA_RATIO], lw[N2_GQA_RATIO];
    float o0[N2_GQA_RATIO], o1[N2_GQA_RATIO], o2[N2_GQA_RATIO], o3[N2_GQA_RATIO];
    #pragma unroll
    for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
        mw[gq] = (sp == 0 && wid == 0) ? s_sink[gq] : -1e30f;
        lw[gq] = (sp == 0 && wid == 0) ? 1.0f : 0.0f;
        o0[gq] = 0.0f; o1[gq] = 0.0f; o2[gq] = 0.0f; o3[gq] = 0.0f;
    }

    int s_start = (n_ctx * sp) / split_k;
    int s_end = (n_ctx * (sp + 1)) / split_k;
    const float inv_sq = N2_INV_SQRT_HD;
    for (int idx = s_start + wid; idx < s_end; idx += 4) {
        int p = p_start + idx;
        int slot = local_l ? (p & N2_SLIDING_MASK) : p;
        int hs = slot * N2_N_KV_HEADS + kv_h;
        float sk = fp16_to_f32(k_sc[hs * 4 + g]);
        float sv = fp16_to_f32(v_sc[hs * 4 + g]);
        unsigned short pk = ((const unsigned short*)(k_q4 + hs * 64))[lane];
        unsigned short pv = ((const unsigned short*)(v_q4 + hs * 64))[lane];
        float k0 = (float)((int)(pk & 15u) - 8) * sk;
        float k1 = (float)((int)((pk >> 4) & 15u) - 8) * sk;
        float k2 = (float)((int)((pk >> 8) & 15u) - 8) * sk;
        float k3 = (float)((int)(pk >> 12) - 8) * sk;
        float v0 = (float)((int)(pv & 15u) - 8) * sv;
        float v1 = (float)((int)((pv >> 4) & 15u) - 8) * sv;
        float v2 = (float)((int)((pv >> 8) & 15u) - 8) * sv;
        float v3 = (float)((int)(pv >> 12) - 8) * sv;
        int delta = pos - p;
        bool has_rpb = (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW);
        float rp_val = (has_rpb && lane < N2_RPB_RANK) ? bf16_to_f32(rpb_proj[lane * N2_SLIDING_WINDOW + delta]) : 0.0f;
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
            float dot = warp_sum(q0[gq] * k0 + q1[gq] * k1 + q2[gq] * k2 + q3[gq] * k3);
            float rpb_b = 0.0f;
            if (has_rpb) {
                float rt = (lane < N2_RPB_RANK) ? (s_rq[gq][lane] * rp_val) : 0.0f;
                rpb_b = warp_sum(rt);
            }
            float score = __shfl_sync(0xFFFFFFFFu, dot * inv_sq + rpb_b, 0);
            float m_new = fmaxf(mw[gq], score);
            float alpha = expf(mw[gq] - m_new);
            float beta = expf(score - m_new);
            o0[gq] = o0[gq] * alpha + beta * v0;
            o1[gq] = o1[gq] * alpha + beta * v1;
            o2[gq] = o2[gq] * alpha + beta * v2;
            o3[gq] = o3[gq] * alpha + beta * v3;
            lw[gq] = lw[gq] * alpha + beta;
            mw[gq] = m_new;
        }
    }

    __shared__ float sm[4], sl[4], so[4][128];
    #pragma unroll
    for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
        int head = head_base + gq;
        if (lane == 0) { sm[wid] = mw[gq]; sl[wid] = lw[gq]; }
        so[wid][d_base + 0] = o0[gq]; so[wid][d_base + 1] = o1[gq];
        so[wid][d_base + 2] = o2[gq]; so[wid][d_base + 3] = o3[gq];
        __syncthreads();
        float mg = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float a0 = expf(sm[0] - mg), a1 = expf(sm[1] - mg), a2 = expf(sm[2] - mg), a3 = expf(sm[3] - mg);
        float lg = sl[0] * a0 + sl[1] * a1 + sl[2] * a2 + sl[3] * a3;
        int d = threadIdx.x;
        float od = so[0][d] * a0 + so[1][d] * a1 + so[2][d] * a2 + so[3][d] * a3;
        if (split_k == 1) {
            attn_out[(t * N2_N_HEADS + head) * N2_HEAD_DIM + d] = od / lg;
        } else {
            int pidx = (t * N2_N_HEADS + head) * split_k + sp;
            if (d == 0) { partial_m[pidx] = mg; partial_l[pidx] = lg; }
            partial_o[pidx * N2_HEAD_DIM + d] = od;
        }
        __syncthreads();
    }
}

extern "C" __global__ void k_attn_prefill_mma_q8(
    const float* __restrict__ q,
    const signed char* __restrict__ k_q8, const unsigned short* __restrict__ k_sc,
    const signed char* __restrict__ v_q8, const unsigned short* __restrict__ v_sc,
    const float* __restrict__ rpb_q, const unsigned short* __restrict__ rpb_proj,
    const unsigned short* __restrict__ sink_w, const float* __restrict__ h_q,
    float* __restrict__ attn_out, int pos0_val, int local_l, int B, const int* pos0_ptr
) {
#if __CUDA_ARCH__ >= 750
    int pos0 = pos0_ptr ? *pos0_ptr : pos0_val;
    int head = blockIdx.x;
    int t0 = blockIdx.y * 16;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 16) t_cnt = 16;
    int kv_h = head / N2_GQA_RATIO;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;

    __shared__ unsigned int sQ[16][68];
    __shared__ unsigned int sK[16][68];
    __shared__ unsigned short sV[16][136];
    __shared__ float sRQ[16][N2_RPB_RANK];
    __shared__ float sS[16][16];
    __shared__ unsigned int sP[16][8];
    __shared__ float s_mw[16], s_lw[16], s_alpha[16];

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 6;
        int d2 = idx & 63;
        if (qt < t_cnt) {
            const float2 qv = *((const float2*)(q + ((t0 + qt) * N2_N_HEADS + head) * N2_HEAD_DIM + d2 * 2));
            sQ[qt][d2] = f32x2_to_f16x2(qv.x, qv.y);
        } else {
            sQ[qt][d2] = 0u;
        }
    }
    for (int s = 0; s < 2; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 4;
        int l = idx & 15;
        sRQ[qt][l] = (qt < t_cnt) ? rpb_q[((t0 + qt) * N2_N_HEADS + head) * N2_RPB_RANK + l] : 0.0f;
    }
    for (int qt = wid; qt < t_cnt; qt += 4) {
        float sp = 0.0f;
        if (sink_w) {
            const unsigned short* sw = sink_w + head * N2_HIDDEN;
            const float* hqt = h_q + (t0 + qt) * N2_HIDDEN;
            for (int c = lane; c < N2_HIDDEN; c += 32) sp += bf16_to_f32(sw[c]) * hqt[c];
        }
        sp = warp_sum(sp);
        if (lane == 0) { s_mw[qt] = sp; s_lw[qt] = 1.0f; }
    }
    if (threadIdx.x < 16 && threadIdx.x >= t_cnt) {
        s_mw[threadIdx.x] = -1e30f;
        s_lw[threadIdx.x] = 1.0f;
    }
    __syncthreads();

    float accO[4][4] = {};
    int p_min = local_l ? max(0, (pos0 + t0) - N2_SLIDING_WINDOW + 1) : 0;
    int p_max = pos0 + t0 + t_cnt - 1;
    const float inv_sq = N2_INV_SQRT_HD;

    for (int p0 = p_min; p0 <= p_max; p0 += 16) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 128 + threadIdx.x;
            int kt = idx >> 6;
            int d2 = idx & 63;
            int p = p0 + kt;
            if (p <= p_max) {
                int slot = local_l ? (p & N2_SLIDING_MASK) : p;
                int hs = slot * N2_N_KV_HEADS + kv_h;
                int g = d2 >> 4;
                float sk = fp16_to_f32(k_sc[hs * 4 + g]);
                float sv = fp16_to_f32(v_sc[hs * 4 + g]);
                const signed char* kp = k_q8 + hs * N2_HEAD_DIM + d2 * 2;
                const signed char* vp = v_q8 + hs * N2_HEAD_DIM + d2 * 2;
                sK[kt][d2] = f32x2_to_f16x2((float)kp[0] * sk, (float)kp[1] * sk);
                *((unsigned int*)(&sV[kt][d2 * 2])) = f32x2_to_f16x2((float)vp[0] * sv, (float)vp[1] * sv);
            } else {
                sK[kt][d2] = 0u;
                *((unsigned int*)(&sV[kt][d2 * 2])) = 0u;
            }
        }
        __syncthreads();

        if (wid < 2) {
            float accS[4] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int k8 = kk * 8;
                unsigned int a0 = sQ[gid][k8 + tid];
                unsigned int a1 = sQ[gid + 8][k8 + tid];
                unsigned int a2 = sQ[gid][k8 + tid + 4];
                unsigned int a3 = sQ[gid + 8][k8 + tid + 4];
                int c0 = wid * 8 + gid;
                unsigned int b0 = sK[c0][k8 + tid];
                unsigned int b1 = sK[c0][k8 + tid + 4];
                mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
            }
            int c0 = wid * 8 + tid * 2;
            sS[gid][c0] = accS[0];
            sS[gid][c0 + 1] = accS[1];
            sS[gid + 8][c0] = accS[2];
            sS[gid + 8][c0 + 1] = accS[3];
        }
        __syncthreads();

        for (int r = wid; r < t_cnt; r += 4) {
            int pos = pos0 + t0 + r;
            float sc = -1e30f;
            if (lane < 16) {
                int p = p0 + lane;
                int delta = pos - p;
                if (p <= pos && (!local_l || delta < N2_SLIDING_WINDOW)) {
                    float rpb_b = 0.0f;
                    if (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW) {
                        for (int l = 0; l < N2_RPB_RANK; ++l) rpb_b += sRQ[r][l] * bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + delta]);
                    }
                    sc = sS[r][lane] * inv_sq + rpb_b;
                }
            }
            float rmax = sc;
            for (int off = 8; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            rmax = __shfl_sync(0xFFFFFFFFu, rmax, 0);

            float m_old = s_mw[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = expf(m_old - m_new);
            float w = (lane < 16 && sc > -1e29f) ? expf(sc - m_new) : 0.0f;
            float rsum = w;
            for (int off = 8; off >= 1; off >>= 1) rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
            rsum = __shfl_sync(0xFFFFFFFFu, rsum, 0);

            if (lane == 0) {
                s_mw[r] = m_new;
                s_lw[r] = s_lw[r] * alpha + rsum;
                s_alpha[r] = alpha;
            }
            float w0 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2);
            float w1 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2 + 1);
            if (lane < 8) {
                sP[r][lane] = f32x2_to_f16x2(w0, w1);
            }
        }
        __syncthreads();

        float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
        float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
        unsigned int a0 = sP[gid][tid];
        unsigned int a1 = sP[gid + 8][tid];
        unsigned int a2 = sP[gid][tid + 4];
        unsigned int a3 = sP[gid + 8][tid + 4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            accO[ni][0] *= ag0; accO[ni][1] *= ag0;
            accO[ni][2] *= ag1; accO[ni][3] *= ag1;
            int d = wid * 32 + ni * 8 + gid;
            int k0 = tid * 2;
            unsigned int b0 = (unsigned int)sV[k0][d] | ((unsigned int)sV[k0 + 1][d] << 16);
            unsigned int b1 = (unsigned int)sV[k0 + 8][d] | ((unsigned int)sV[k0 + 9][d] << 16);
            mma_m16n8k16_f16(accO[ni][0], accO[ni][1], accO[ni][2], accO[ni][3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    float l0 = (gid < t_cnt) ? (1.0f / s_lw[gid]) : 0.0f;
    float l1 = (gid + 8 < t_cnt) ? (1.0f / s_lw[gid + 8]) : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int d0 = wid * 32 + ni * 8 + tid * 2;
        if (gid < t_cnt) {
            attn_out[((t0 + gid) * N2_N_HEADS + head) * N2_HEAD_DIM + d0] = accO[ni][0] * l0;
            attn_out[((t0 + gid) * N2_N_HEADS + head) * N2_HEAD_DIM + d0 + 1] = accO[ni][1] * l0;
        }
        if (gid + 8 < t_cnt) {
            attn_out[((t0 + gid + 8) * N2_N_HEADS + head) * N2_HEAD_DIM + d0] = accO[ni][2] * l1;
            attn_out[((t0 + gid + 8) * N2_N_HEADS + head) * N2_HEAD_DIM + d0 + 1] = accO[ni][3] * l1;
        }
    }
#endif
}

extern "C" __global__ void k_attn_q8(
    const float* q,
    const signed char* k_q8, const unsigned short* k_sc,
    const signed char* v_q8, const unsigned short* v_sc,
    const float* rpb_q, const unsigned short* rpb_proj,
    const unsigned short* sink_w, const float* h_q,
    float* attn_out, int pos0, int local_l, const int* pos0_ptr,
    int split_k, float* partial_m, float* partial_l, float* partial_o
) {
    // GQA shared K/V: gridDim = (N2_N_KV_HEADS, B, split_k), blockDim = 128 (4 warps)
    int kv_h = blockIdx.x;
    int head_base = kv_h * N2_GQA_RATIO;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int pos = (pos0_ptr ? *pos0_ptr : pos0) + t;
    int p_start = local_l ? max(0, pos - N2_SLIDING_WINDOW + 1) : 0;
    int n_ctx = pos - p_start + 1;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d_base = lane * 4;
    int g = lane >> 3;

    float q0[N2_GQA_RATIO], q1[N2_GQA_RATIO], q2[N2_GQA_RATIO], q3[N2_GQA_RATIO];
    #pragma unroll
    for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
        const float* qh = q + (t * N2_N_HEADS + (head_base + gq)) * N2_HEAD_DIM;
        q0[gq] = qh[d_base + 0]; q1[gq] = qh[d_base + 1]; q2[gq] = qh[d_base + 2]; q3[gq] = qh[d_base + 3];
    }

    __shared__ float s_rq[N2_GQA_RATIO][N2_RPB_RANK];
    __shared__ float s_sink[N2_GQA_RATIO];
    __shared__ float wsink[4];
    if (threadIdx.x < N2_RPB_RANK) {
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
            s_rq[gq][threadIdx.x] = rpb_q[(t * N2_N_HEADS + (head_base + gq)) * N2_RPB_RANK + threadIdx.x];
        }
    }

    if (sp == 0) {
        float sink_part[N2_GQA_RATIO];
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) sink_part[gq] = 0.0f;
        if (sink_w) {
            const float* hqt = h_q + t * N2_HIDDEN;
            for (int c = threadIdx.x; c < N2_HIDDEN; c += 128) {
                float hv = hqt[c];
                #pragma unroll
                for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
                    sink_part[gq] += bf16_to_f32(sink_w[(head_base + gq) * N2_HIDDEN + c]) * hv;
                }
            }
        }
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
            float sp_g = warp_sum(sink_part[gq]);
            if (lane == 0) wsink[wid] = sp_g;
            __syncthreads();
            if (threadIdx.x == 0) s_sink[gq] = wsink[0] + wsink[1] + wsink[2] + wsink[3];
            __syncthreads();
        }
    }
    __syncthreads();

    float mw[N2_GQA_RATIO], lw[N2_GQA_RATIO];
    float o0[N2_GQA_RATIO], o1[N2_GQA_RATIO], o2[N2_GQA_RATIO], o3[N2_GQA_RATIO];
    #pragma unroll
    for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
        mw[gq] = (sp == 0 && wid == 0) ? s_sink[gq] : -1e30f;
        lw[gq] = (sp == 0 && wid == 0) ? 1.0f : 0.0f;
        o0[gq] = 0.0f; o1[gq] = 0.0f; o2[gq] = 0.0f; o3[gq] = 0.0f;
    }

    int s_start = (n_ctx * sp) / split_k;
    int s_end = (n_ctx * (sp + 1)) / split_k;
    const float inv_sq = N2_INV_SQRT_HD;
    for (int idx = s_start + wid; idx < s_end; idx += 4) {
        int p = p_start + idx;
        int slot = local_l ? (p & N2_SLIDING_MASK) : p;
        int hs = slot * N2_N_KV_HEADS + kv_h;
        float sk = fp16_to_f32(k_sc[hs * 4 + g]);
        float sv = fp16_to_f32(v_sc[hs * 4 + g]);
        const char4 pk = *((const char4*)(k_q8 + hs * N2_HEAD_DIM + d_base));
        const char4 pv = *((const char4*)(v_q8 + hs * N2_HEAD_DIM + d_base));
        float k0 = (float)pk.x * sk, k1 = (float)pk.y * sk, k2 = (float)pk.z * sk, k3 = (float)pk.w * sk;
        float v0 = (float)pv.x * sv, v1 = (float)pv.y * sv, v2 = (float)pv.z * sv, v3 = (float)pv.w * sv;
        int delta = pos - p;
        bool has_rpb = (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW);
        float rp_val = (has_rpb && lane < N2_RPB_RANK) ? bf16_to_f32(rpb_proj[lane * N2_SLIDING_WINDOW + delta]) : 0.0f;
        #pragma unroll
        for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
            float dot = warp_sum(q0[gq] * k0 + q1[gq] * k1 + q2[gq] * k2 + q3[gq] * k3);
            float rpb_b = 0.0f;
            if (has_rpb) {
                float rt = (lane < N2_RPB_RANK) ? (s_rq[gq][lane] * rp_val) : 0.0f;
                rpb_b = warp_sum(rt);
            }
            float score = __shfl_sync(0xFFFFFFFFu, dot * inv_sq + rpb_b, 0);
            float m_new = fmaxf(mw[gq], score);
            float alpha = expf(mw[gq] - m_new);
            float beta = expf(score - m_new);
            o0[gq] = o0[gq] * alpha + beta * v0;
            o1[gq] = o1[gq] * alpha + beta * v1;
            o2[gq] = o2[gq] * alpha + beta * v2;
            o3[gq] = o3[gq] * alpha + beta * v3;
            lw[gq] = lw[gq] * alpha + beta;
            mw[gq] = m_new;
        }
    }

    __shared__ float sm[4], sl[4], so[4][128];
    #pragma unroll
    for (int gq = 0; gq < N2_GQA_RATIO; ++gq) {
        int head = head_base + gq;
        if (lane == 0) { sm[wid] = mw[gq]; sl[wid] = lw[gq]; }
        so[wid][d_base + 0] = o0[gq]; so[wid][d_base + 1] = o1[gq];
        so[wid][d_base + 2] = o2[gq]; so[wid][d_base + 3] = o3[gq];
        __syncthreads();
        float mg = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float a0 = expf(sm[0] - mg), a1 = expf(sm[1] - mg), a2 = expf(sm[2] - mg), a3 = expf(sm[3] - mg);
        float lg = sl[0] * a0 + sl[1] * a1 + sl[2] * a2 + sl[3] * a3;
        int d = threadIdx.x;
        float od = so[0][d] * a0 + so[1][d] * a1 + so[2][d] * a2 + so[3][d] * a3;
        if (split_k == 1) {
            attn_out[(t * N2_N_HEADS + head) * N2_HEAD_DIM + d] = od / lg;
        } else {
            int pidx = (t * N2_N_HEADS + head) * split_k + sp;
            if (d == 0) { partial_m[pidx] = mg; partial_l[pidx] = lg; }
            partial_o[pidx * N2_HEAD_DIM + d] = od;
        }
        __syncthreads();
    }
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_16_z(void* smem, const void* gmem, bool valid) {
    unsigned int sp = (unsigned int)__cvta_generic_to_shared(smem);
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sp), "l"(gmem), "r"(src_sz));
}
__device__ __forceinline__ void cp_async_8_z(void* smem, const void* gmem, bool valid) {
    unsigned int sp = (unsigned int)__cvta_generic_to_shared(smem);
    int src_sz = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(sp), "l"(gmem), "r"(src_sz));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ unsigned int q4_pair_to_f16x2(unsigned int lo_nib, unsigned int hi_nib, unsigned int sk2) {
    unsigned int h = ((lo_nib & 0xFu) | ((hi_nib & 0xFu) << 16)) | 0x64006400u;
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(h) : "r"(0x64086408u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h) : "r"(sk2));
    return h;
}
__device__ __forceinline__ void ldmatrix_x4(unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3, const void* smem) {
    unsigned int sp = (unsigned int)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sp));
}
__device__ __forceinline__ void ldmatrix_x4_trans(unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3, const void* smem) {
    unsigned int sp = (unsigned int)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sp));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned int& r0, unsigned int& r1, const void* smem) {
    unsigned int sp = (unsigned int)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(sp));
}
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem) {
    unsigned int sp = (unsigned int)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sp), "l"(gmem));
}
__device__ __forceinline__ void cp_async_8(void* smem, const void* gmem) {
    unsigned int sp = (unsigned int)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sp), "l"(gmem));
}
#endif

extern "C" __global__ void k_attn_prefill_mma_split(
    const float* __restrict__ q, const unsigned short* __restrict__ k_cache, const unsigned short* __restrict__ v_cache,
    const float* __restrict__ rpb_q, const unsigned short* __restrict__ rpb_proj,
    const unsigned short* __restrict__ sink_w, const float* __restrict__ h_q,
    int pos0_val, int local_l, int B, const int* pos0_ptr,
    int n_splits, float* __restrict__ partial_m, float* __restrict__ partial_l, float* __restrict__ partial_o
) {
#if __CUDA_ARCH__ >= 750
    // grid: (24, (B + 15) / 16, n_splits), block: 128 (4 warps)
    int pos0 = pos0_ptr ? *pos0_ptr : pos0_val;
    int head = blockIdx.x;
    int t0 = blockIdx.y * 16;
    int sp = blockIdx.z;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 16) t_cnt = 16;
    int kv_h = head / N2_GQA_RATIO;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;

#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned int sQ[16][68];
    __shared__ __align__(16) unsigned int sK[2][16][68];
    __shared__ __align__(16) unsigned short sV[2][16][136];
    __shared__ float sS[16][16];
    __shared__ float sS2[16][16];
    __shared__ __align__(16) unsigned int sP[16][8];
    __shared__ float s_mw[16], s_lw[16], s_alpha[16];
#else
    __shared__ unsigned int sQ[16][68];
    __shared__ unsigned int sK[16][68];
    __shared__ unsigned short sV[16][136];
    __shared__ float sRQ[16][N2_RPB_RANK];
    __shared__ float sS[16][16];
    __shared__ unsigned int sP[16][8];
    __shared__ float s_mw[16], s_lw[16], s_alpha[16];
#endif

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 6;
        int d2 = idx & 63;
        if (qt < t_cnt) {
            const float2 qv = *((const float2*)(q + ((t0 + qt) * N2_N_HEADS + head) * N2_HEAD_DIM + d2 * 2));
            sQ[qt][d2] = f32x2_to_f16x2(qv.x, qv.y);
        } else {
            sQ[qt][d2] = 0u;
        }
    }
#if __CUDA_ARCH__ < 800
    for (int s = 0; s < 2; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 4;
        int l = idx & 15;
        sRQ[qt][l] = (qt < t_cnt) ? rpb_q[((t0 + qt) * N2_N_HEADS + head) * N2_RPB_RANK + l] : 0.0f;
    }
#endif
    if (sp == 0) {
        for (int qt = wid; qt < t_cnt; qt += 4) {
            float sp_s = 0.0f;
            if (sink_w) {
                const unsigned short* sw = sink_w + head * N2_HIDDEN;
                const float* hqt = h_q + (t0 + qt) * N2_HIDDEN;
                for (int c = lane; c < N2_HIDDEN; c += 32) sp_s += bf16_to_f32(sw[c]) * hqt[c];
            }
            sp_s = warp_sum(sp_s);
            if (lane == 0) { s_mw[qt] = sp_s; s_lw[qt] = 1.0f; }
        }
        if (threadIdx.x < 16 && threadIdx.x >= t_cnt) {
            s_mw[threadIdx.x] = -1e30f;
            s_lw[threadIdx.x] = 0.0f;
        }
    } else {
        if (threadIdx.x < 16) {
            s_mw[threadIdx.x] = -1e30f;
            s_lw[threadIdx.x] = 0.0f;
        }
    }
    __syncthreads();

    float accO[4][4] = {};
    int p_min = local_l ? max(0, (pos0 + t0) - N2_SLIDING_WINDOW + 1) : 0;
    int p_max = pos0 + t0 + t_cnt - 1;
    int n_tiles = (p_max - p_min + 1 + 15) >> 4;
    int tile_start = (n_tiles * sp) / n_splits;
    int tile_end = (n_tiles * (sp + 1)) / n_splits;
    int s_p_min = p_min + (tile_start << 4);
    int s_p_max = min(p_max, p_min + (tile_end << 4) - 1);
    const float inv_sq = N2_INV_SQRT_HD;

#if __CUDA_ARCH__ >= 800
    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    const float inv_sq_l2 = inv_sq * LOG2E;
    if (sp == 0 && threadIdx.x < t_cnt) s_mw[threadIdx.x] *= LOG2E;
    __syncthreads();
    if (s_p_min <= s_p_max) {
        auto issue_kv_bulk = [&](int stg, int p_base) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 128 + threadIdx.x;
                int kt = idx >> 4;
                int c8 = idx & 15;
                int p = p_base + kt;
                int slot = local_l ? (p & N2_SLIDING_MASK) : p;
                cp_async_16(&sK[stg][kt][c8 * 4], k_cache + (slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + c8 * 8);
                cp_async_16(&sV[stg][kt][c8 * 8], v_cache + (slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + c8 * 8);
            }
            cp_async_commit();
        };
        auto issue_kv = [&](int stg, int p_base) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 128 + threadIdx.x;
                int kt = idx >> 4;
                int c8 = idx & 15;
                int p = p_base + kt;
                bool ok = (p <= s_p_max);
                int slot = ok ? (local_l ? (p & N2_SLIDING_MASK) : p) : 0;
                cp_async_16_z(&sK[stg][kt][c8 * 4], k_cache + (slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + c8 * 8, ok);
                cp_async_16_z(&sV[stg][kt][c8 * 8], v_cache + (slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + c8 * 8, ok);
            }
            cp_async_commit();
        };

        int half_k = wid >> 1;
        int nw = wid & 1;
        int q_row = lane & 15;
        int q_col = (lane >> 4) << 2;
        int k_row = nw * 8 + (lane & 7);
        int k_col = ((lane >> 3) & 1) << 2;
        int v_col = wid * 32 + ((lane >> 4) << 3);
        int sm_c = lane & 15;
        int sm_hi = lane & 16;

        int cur = 0;
        issue_kv(0, s_p_min);
        cp_async_wait0();
        __syncthreads();

        int bulk_limit = min(s_p_max, (pos0 + t0) - N2_SLIDING_WINDOW);
        int p0 = s_p_min;
        for (; p0 + 15 <= bulk_limit; p0 += 16) {
            int p_nxt = p0 + 16;
            if (p_nxt + 15 <= s_p_max) issue_kv_bulk(cur ^ 1, p_nxt);
            else if (p_nxt <= s_p_max) issue_kv(cur ^ 1, p_nxt);

            {
                float accS[4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    int k8 = (half_k * 4 + kk) * 8;
                    unsigned int a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &sQ[q_row][k8 + q_col]);
                    ldmatrix_x2(b0, b1, &sK[cur][k_row][k8 + k_col]);
                    mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
                }
                int c0 = nw * 8 + tid * 2;
                float (*dstS)[16] = half_k ? sS2 : sS;
                dstS[gid][c0] = accS[0];
                dstS[gid][c0 + 1] = accS[1];
                dstS[gid + 8][c0] = accS[2];
                dstS[gid + 8][c0 + 1] = accS[3];
            }
            __syncthreads();

            #pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                int r = wid + rb * 4 + (sm_hi ? 8 : 0);
                bool r_ok = (r < t_cnt);
                float sc = r_ok ? ((sS[r][sm_c] + sS2[r][sm_c]) * inv_sq_l2) : -1e30f;
                float rmax = sc;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                float m_old = r_ok ? s_mw[r] : -1e30f;
                float m_new = fmaxf(m_old, rmax);
                float alpha = exp2f(m_old - m_new);
                float w = r_ok ? exp2f(sc - m_new) : 0.0f;
                float rsum = w;
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                if (r_ok && sm_c == 0) {
                    s_mw[r] = m_new;
                    s_lw[r] = s_lw[r] * alpha + rsum;
                    s_alpha[r] = alpha;
                }
                int src_l = sm_hi + ((lane & 7) << 1);
                float w0 = __shfl_sync(0xFFFFFFFFu, w, src_l);
                float w1 = __shfl_sync(0xFFFFFFFFu, w, src_l + 1);
                if (r_ok && sm_c < 8) sP[r][sm_c] = f32x2_to_f16x2(w0, w1);
            }
            __syncthreads();

            float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
            float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
            unsigned int a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sP[q_row][q_col]);
            unsigned int b0, b1, b2, b3;
            ldmatrix_x4_trans(b0, b1, b2, b3, &sV[cur][q_row][v_col]);
            accO[0][0] *= ag0; accO[0][1] *= ag0; accO[0][2] *= ag1; accO[0][3] *= ag1;
            mma_m16n8k16_f16(accO[0][0], accO[0][1], accO[0][2], accO[0][3], a0, a1, a2, a3, b0, b1);
            accO[1][0] *= ag0; accO[1][1] *= ag0; accO[1][2] *= ag1; accO[1][3] *= ag1;
            mma_m16n8k16_f16(accO[1][0], accO[1][1], accO[1][2], accO[1][3], a0, a1, a2, a3, b2, b3);
            ldmatrix_x4_trans(b0, b1, b2, b3, &sV[cur][q_row][v_col + 16]);
            accO[2][0] *= ag0; accO[2][1] *= ag0; accO[2][2] *= ag1; accO[2][3] *= ag1;
            mma_m16n8k16_f16(accO[2][0], accO[2][1], accO[2][2], accO[2][3], a0, a1, a2, a3, b0, b1);
            accO[3][0] *= ag0; accO[3][1] *= ag0; accO[3][2] *= ag1; accO[3][3] *= ag1;
            mma_m16n8k16_f16(accO[3][0], accO[3][1], accO[3][2], accO[3][3], a0, a1, a2, a3, b2, b3);

            if (p_nxt <= s_p_max) {
                cp_async_wait0();
                cur ^= 1;
            }
            __syncthreads();
        }
        for (; p0 <= s_p_max; p0 += 16) {
            int p_nxt = p0 + 16;
            if (p_nxt <= s_p_max) issue_kv(cur ^ 1, p_nxt);

            {
                float accS[4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    int k8 = (half_k * 4 + kk) * 8;
                    unsigned int a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &sQ[q_row][k8 + q_col]);
                    ldmatrix_x2(b0, b1, &sK[cur][k_row][k8 + k_col]);
                    mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
                }
                int c0 = nw * 8 + tid * 2;
                float (*dstS)[16] = half_k ? sS2 : sS;
                dstS[gid][c0] = accS[0];
                dstS[gid][c0 + 1] = accS[1];
                dstS[gid + 8][c0] = accS[2];
                dstS[gid + 8][c0 + 1] = accS[3];
            }
            __syncthreads();

            #pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                int r = wid + rb * 4 + (sm_hi ? 8 : 0);
                bool r_ok = (r < t_cnt);
                float sc = -1e30f;
                if (r_ok) {
                    int pos = pos0 + t0 + r;
                    int p = p0 + sm_c;
                    int delta = pos - p;
                    if (p <= pos && p <= s_p_max && (!local_l || delta < N2_SLIDING_WINDOW)) {
                        float rpb_b = 0.0f;
                        if (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW) {
                            const float* rqp = rpb_q + ((t0 + r) * N2_N_HEADS + head) * N2_RPB_RANK;
                            for (int l = 0; l < N2_RPB_RANK; ++l) rpb_b += rqp[l] * bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + delta]);
                        }
                        sc = (sS[r][sm_c] + sS2[r][sm_c]) * inv_sq_l2 + rpb_b * LOG2E;
                    }
                }
                float rmax = sc;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                float m_old = r_ok ? s_mw[r] : -1e30f;
                float m_new = fmaxf(m_old, rmax);
                float alpha = exp2f(m_old - m_new);
                float w = (r_ok && sc > -1e29f) ? exp2f(sc - m_new) : 0.0f;
                float rsum = w;
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                if (r_ok && sm_c == 0) {
                    s_mw[r] = m_new;
                    s_lw[r] = s_lw[r] * alpha + rsum;
                    s_alpha[r] = alpha;
                }
                int src_l = sm_hi + ((lane & 7) << 1);
                float w0 = __shfl_sync(0xFFFFFFFFu, w, src_l);
                float w1 = __shfl_sync(0xFFFFFFFFu, w, src_l + 1);
                if (r_ok && sm_c < 8) sP[r][sm_c] = f32x2_to_f16x2(w0, w1);
            }
            __syncthreads();

            float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
            float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
            unsigned int a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sP[q_row][q_col]);
            unsigned int b0, b1, b2, b3;
            ldmatrix_x4_trans(b0, b1, b2, b3, &sV[cur][q_row][v_col]);
            accO[0][0] *= ag0; accO[0][1] *= ag0; accO[0][2] *= ag1; accO[0][3] *= ag1;
            mma_m16n8k16_f16(accO[0][0], accO[0][1], accO[0][2], accO[0][3], a0, a1, a2, a3, b0, b1);
            accO[1][0] *= ag0; accO[1][1] *= ag0; accO[1][2] *= ag1; accO[1][3] *= ag1;
            mma_m16n8k16_f16(accO[1][0], accO[1][1], accO[1][2], accO[1][3], a0, a1, a2, a3, b2, b3);
            ldmatrix_x4_trans(b0, b1, b2, b3, &sV[cur][q_row][v_col + 16]);
            accO[2][0] *= ag0; accO[2][1] *= ag0; accO[2][2] *= ag1; accO[2][3] *= ag1;
            mma_m16n8k16_f16(accO[2][0], accO[2][1], accO[2][2], accO[2][3], a0, a1, a2, a3, b0, b1);
            accO[3][0] *= ag0; accO[3][1] *= ag0; accO[3][2] *= ag1; accO[3][3] *= ag1;
            mma_m16n8k16_f16(accO[3][0], accO[3][1], accO[3][2], accO[3][3], a0, a1, a2, a3, b2, b3);

            if (p_nxt <= s_p_max) {
                cp_async_wait0();
                cur ^= 1;
            }
            __syncthreads();
        }
    }
    if (threadIdx.x < t_cnt) s_mw[threadIdx.x] *= LN2;
    __syncthreads();
#else
    for (int p0 = s_p_min; p0 <= s_p_max; p0 += 16) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 128 + threadIdx.x;
            int kt = idx >> 6;
            int d2 = idx & 63;
            int p = p0 + kt;
            if (p <= s_p_max) {
                int slot = local_l ? (p & N2_SLIDING_MASK) : p;
                unsigned int kv = *((const unsigned int*)(k_cache + (slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + d2 * 2));
                unsigned int vv = *((const unsigned int*)(v_cache + (slot * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + d2 * 2));
                sK[kt][d2] = kv;
                *((unsigned int*)(&sV[kt][d2 * 2])) = vv;
            } else {
                sK[kt][d2] = 0u;
                *((unsigned int*)(&sV[kt][d2 * 2])) = 0u;
            }
        }
        __syncthreads();

        if (wid < 2) {
            float accS[4] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int k8 = kk * 8;
                unsigned int a0 = sQ[gid][k8 + tid];
                unsigned int a1 = sQ[gid + 8][k8 + tid];
                unsigned int a2 = sQ[gid][k8 + tid + 4];
                unsigned int a3 = sQ[gid + 8][k8 + tid + 4];
                int c0 = wid * 8 + gid;
                unsigned int b0 = sK[c0][k8 + tid];
                unsigned int b1 = sK[c0][k8 + tid + 4];
                mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
            }
            int c0 = wid * 8 + tid * 2;
            sS[gid][c0] = accS[0];
            sS[gid][c0 + 1] = accS[1];
            sS[gid + 8][c0] = accS[2];
            sS[gid + 8][c0 + 1] = accS[3];
        }
        __syncthreads();

        for (int r = wid; r < t_cnt; r += 4) {
            int pos = pos0 + t0 + r;
            float sc = -1e30f;
            if (lane < 16) {
                int p = p0 + lane;
                int delta = pos - p;
                if (p <= pos && p <= s_p_max && (!local_l || delta < N2_SLIDING_WINDOW)) {
                    float rpb_b = 0.0f;
                    if (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW) {
                        for (int l = 0; l < N2_RPB_RANK; ++l) rpb_b += sRQ[r][l] * bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + delta]);
                    }
                    sc = sS[r][lane] * inv_sq + rpb_b;
                }
            }
            float rmax = sc;
            for (int off = 8; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            rmax = __shfl_sync(0xFFFFFFFFu, rmax, 0);

            float m_old = s_mw[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = expf(m_old - m_new);
            float w = (lane < 16 && sc > -1e29f) ? expf(sc - m_new) : 0.0f;
            float rsum = w;
            for (int off = 8; off >= 1; off >>= 1) rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
            rsum = __shfl_sync(0xFFFFFFFFu, rsum, 0);

            if (lane == 0) {
                s_mw[r] = m_new;
                s_lw[r] = s_lw[r] * alpha + rsum;
                s_alpha[r] = alpha;
            }
            float w0 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2);
            float w1 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2 + 1);
            if (lane < 8) {
                sP[r][lane] = f32x2_to_f16x2(w0, w1);
            }
        }
        __syncthreads();

        float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
        float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
        unsigned int a0 = sP[gid][tid];
        unsigned int a1 = sP[gid + 8][tid];
        unsigned int a2 = sP[gid][tid + 4];
        unsigned int a3 = sP[gid + 8][tid + 4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            accO[ni][0] *= ag0; accO[ni][1] *= ag0;
            accO[ni][2] *= ag1; accO[ni][3] *= ag1;
            int d = wid * 32 + ni * 8 + gid;
            int k0 = tid * 2;
            unsigned int b0 = (unsigned int)sV[k0][d] | ((unsigned int)sV[k0 + 1][d] << 16);
            unsigned int b1 = (unsigned int)sV[k0 + 8][d] | ((unsigned int)sV[k0 + 9][d] << 16);
            mma_m16n8k16_f16(accO[ni][0], accO[ni][1], accO[ni][2], accO[ni][3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }
#endif

    if (wid == 0 && tid == 0) {
        if (gid < t_cnt) {
            int pidx = ((t0 + gid) * N2_N_HEADS + head) * n_splits + sp;
            partial_m[pidx] = s_mw[gid];
            partial_l[pidx] = s_lw[gid];
        }
        if (gid + 8 < t_cnt) {
            int pidx = ((t0 + gid + 8) * N2_N_HEADS + head) * n_splits + sp;
            partial_m[pidx] = s_mw[gid + 8];
            partial_l[pidx] = s_lw[gid + 8];
        }
    }
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int d0 = wid * 32 + ni * 8 + tid * 2;
        if (gid < t_cnt) {
            int pidx = ((t0 + gid) * N2_N_HEADS + head) * n_splits + sp;
            partial_o[pidx * 128 + d0] = accO[ni][0];
            partial_o[pidx * 128 + d0 + 1] = accO[ni][1];
        }
        if (gid + 8 < t_cnt) {
            int pidx = ((t0 + gid + 8) * N2_N_HEADS + head) * n_splits + sp;
            partial_o[pidx * 128 + d0] = accO[ni][2];
            partial_o[pidx * 128 + d0 + 1] = accO[ni][3];
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128, 6) k_attn_prefill_mma_split_q4(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_q4, const unsigned short* __restrict__ k_sc,
    const unsigned char* __restrict__ v_q4, const unsigned short* __restrict__ v_sc,
    const float* __restrict__ rpb_q, const unsigned short* __restrict__ rpb_proj,
    const unsigned short* __restrict__ sink_w, const float* __restrict__ h_q,
    int pos0_val, int local_l, int B, const int* pos0_ptr,
    int n_splits, float* __restrict__ partial_m, float* __restrict__ partial_l, float* __restrict__ partial_o
) {
#if __CUDA_ARCH__ >= 750
    int pos0 = pos0_ptr ? *pos0_ptr : pos0_val;
    int head = blockIdx.x;
    int t0 = blockIdx.y * 16;
    int sp = blockIdx.z;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 16) t_cnt = 16;
    int kv_h = head / N2_GQA_RATIO;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;

#if __CUDA_ARCH__ >= 800
    // Total smem = 4352 + 4352 + 2048 + 2048 + 256 + 256 + 1024 + 1024 + 512 + 192 = 16,064 B -> 6 blocks/SM on sm_86!
    __shared__ __align__(16) unsigned int sQ[16][68];
    __shared__ __align__(16) unsigned short sKV[16][136];
    __shared__ __align__(16) unsigned char sKq_raw[2][16][64];
    __shared__ __align__(16) unsigned char sVq_raw[2][16][64];
    __shared__ __align__(8)  unsigned short sKsc_raw[2][16][4];
    __shared__ __align__(8)  unsigned short sVsc_raw[2][16][4];
    __shared__ float sS[16][16];
    __shared__ float sS2[16][16];
    __shared__ __align__(16) unsigned int sP[16][8];
    __shared__ float s_mw[16], s_lw[16], s_alpha[16];
#else
    __shared__ unsigned int sQ[16][68];
    __shared__ unsigned int sK[16][68];
    __shared__ unsigned short sV[16][136];
    __shared__ float sRQ[16][N2_RPB_RANK];
    __shared__ float sS[16][16];
    __shared__ unsigned int sP[16][8];
    __shared__ float s_mw[16], s_lw[16], s_alpha[16];
#endif

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 6;
        int d2 = idx & 63;
        if (qt < t_cnt) {
            const float2 qv = *((const float2*)(q + ((t0 + qt) * N2_N_HEADS + head) * N2_HEAD_DIM + d2 * 2));
            sQ[qt][d2] = f32x2_to_f16x2(qv.x, qv.y);
        } else {
            sQ[qt][d2] = 0u;
        }
    }
#if __CUDA_ARCH__ < 800
    for (int s = 0; s < 2; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 4;
        int l = idx & 15;
        sRQ[qt][l] = (qt < t_cnt) ? rpb_q[((t0 + qt) * N2_N_HEADS + head) * N2_RPB_RANK + l] : 0.0f;
    }
#endif
    if (sp == 0) {
        for (int qt = wid; qt < t_cnt; qt += 4) {
            float sp_s = 0.0f;
            if (sink_w) {
                const unsigned short* sw = sink_w + head * N2_HIDDEN;
                const float* hqt = h_q + (t0 + qt) * N2_HIDDEN;
                for (int c = lane; c < N2_HIDDEN; c += 32) sp_s += bf16_to_f32(sw[c]) * hqt[c];
            }
            sp_s = warp_sum(sp_s);
            if (lane == 0) { s_mw[qt] = sp_s; s_lw[qt] = 1.0f; }
        }
        if (threadIdx.x < 16 && threadIdx.x >= t_cnt) {
            s_mw[threadIdx.x] = -1e30f;
            s_lw[threadIdx.x] = 0.0f;
        }
    } else {
        if (threadIdx.x < 16) {
            s_mw[threadIdx.x] = -1e30f;
            s_lw[threadIdx.x] = 0.0f;
        }
    }
    __syncthreads();

    float accO[4][4] = {};
    int p_min = local_l ? max(0, (pos0 + t0) - N2_SLIDING_WINDOW + 1) : 0;
    int p_max = pos0 + t0 + t_cnt - 1;
    int n_tiles = (p_max - p_min + 1 + 15) >> 4;
    int tile_start = (n_tiles * sp) / n_splits;
    int tile_end = (n_tiles * (sp + 1)) / n_splits;
    int s_p_min = p_min + (tile_start << 4);
    int s_p_max = min(p_max, p_min + (tile_end << 4) - 1);
    const float inv_sq = N2_INV_SQRT_HD;

#if __CUDA_ARCH__ >= 800
    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    const float inv_sq_l2 = inv_sq * LOG2E;
    if (sp == 0 && threadIdx.x < t_cnt) s_mw[threadIdx.x] *= LOG2E;
    __syncthreads();
    if (s_p_min <= s_p_max) {
        auto issue_raw_q4_bulk = [&](int stg, int p_base) {
            int row = (threadIdx.x & 63) >> 2;
            int c16 = threadIdx.x & 3;
            int p = p_base + row;
            int slot = local_l ? (p & N2_SLIDING_MASK) : p;
            int hs = slot * N2_N_KV_HEADS + kv_h;
            if (threadIdx.x < 64) {
                cp_async_16(&sKq_raw[stg][row][c16 * 16], k_q4 + hs * 64 + c16 * 16);
            } else {
                cp_async_16(&sVq_raw[stg][row][c16 * 16], v_q4 + hs * 64 + c16 * 16);
            }
            if (threadIdx.x < 32) {
                int srow = threadIdx.x & 15;
                int sp_p = p_base + srow;
                int sslot = local_l ? (sp_p & N2_SLIDING_MASK) : sp_p;
                int shs = sslot * N2_N_KV_HEADS + kv_h;
                if (threadIdx.x < 16) {
                    cp_async_8(&sKsc_raw[stg][srow][0], k_sc + shs * 4);
                } else {
                    cp_async_8(&sVsc_raw[stg][srow][0], v_sc + shs * 4);
                }
            }
            cp_async_commit();
        };
        auto issue_raw_q4 = [&](int stg, int p_base) {
            int row = (threadIdx.x & 63) >> 2;
            int c16 = threadIdx.x & 3;
            int p = p_base + row;
            bool ok = (p <= s_p_max);
            int slot = ok ? (local_l ? (p & N2_SLIDING_MASK) : p) : 0;
            int hs = slot * N2_N_KV_HEADS + kv_h;
            if (threadIdx.x < 64) {
                cp_async_16_z(&sKq_raw[stg][row][c16 * 16], k_q4 + hs * 64 + c16 * 16, ok);
            } else {
                cp_async_16_z(&sVq_raw[stg][row][c16 * 16], v_q4 + hs * 64 + c16 * 16, ok);
            }
            if (threadIdx.x < 32) {
                int srow = threadIdx.x & 15;
                int sp_p = p_base + srow;
                bool sok = (sp_p <= s_p_max);
                int sslot = sok ? (local_l ? (sp_p & N2_SLIDING_MASK) : sp_p) : 0;
                int shs = sslot * N2_N_KV_HEADS + kv_h;
                if (threadIdx.x < 16) {
                    cp_async_8_z(&sKsc_raw[stg][srow][0], k_sc + shs * 4, sok);
                } else {
                    cp_async_8_z(&sVsc_raw[stg][srow][0], v_sc + shs * 4, sok);
                }
            }
            cp_async_commit();
        };

        unsigned int (*sK)[68] = (unsigned int (*)[68])sKV;
        int half_k = wid >> 1;
        int nw = wid & 1;
        int q_row = lane & 15;
        int q_col = (lane >> 4) << 2;
        int k_row = nw * 8 + (lane & 7);
        int k_col = ((lane >> 3) & 1) << 2;
        int v_col = wid * 32 + ((lane >> 4) << 3);
        int sm_c = lane & 15;
        int sm_hi = lane & 16;
        int r0 = wid + (sm_hi ? 8 : 0);
        int r1 = wid + 4 + (sm_hi ? 8 : 0);
        bool r0_ok = (r0 < t_cnt);
        bool r1_ok = (r1 < t_cnt);
        float m0 = r0_ok ? s_mw[r0] : -1e30f;
        float m1 = r1_ok ? s_mw[r1] : -1e30f;
        float l0_r = r0_ok ? s_lw[r0] : 0.0f;
        float l1_r = r1_ok ? s_lw[r1] : 0.0f;

        int cur = 0;
        issue_raw_q4(0, s_p_min);
        cp_async_wait0();
        __syncthreads();

        int bulk_limit = min(s_p_max, (pos0 + t0) - N2_SLIDING_WINDOW);
        int p0 = s_p_min;
        for (; p0 + 15 <= bulk_limit; p0 += 16) {
            int p_nxt = p0 + 16;
            if (p_nxt + 15 <= s_p_max) issue_raw_q4_bulk(cur ^ 1, p_nxt);
            else if (p_nxt <= s_p_max) issue_raw_q4(cur ^ 1, p_nxt);

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 128 + threadIdx.x;
                int kt = idx >> 4;
                int c4 = idx & 15;
                int g = c4 >> 2;
                unsigned int sk = (unsigned int)sKsc_raw[cur][kt][g];
                unsigned int sk2 = sk | (sk << 16);
                unsigned int w = ((const unsigned int*)sKq_raw[cur][kt])[c4];
                uint4 qv;
                qv.x = q4_pair_to_f16x2(w,       w >> 4,  sk2);
                qv.y = q4_pair_to_f16x2(w >> 8,  w >> 12, sk2);
                qv.z = q4_pair_to_f16x2(w >> 16, w >> 20, sk2);
                qv.w = q4_pair_to_f16x2(w >> 24, w >> 28, sk2);
                *((uint4*)(&sKV[kt][c4 * 8])) = qv;
            }
            __syncthreads();

            {
                float accS[4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    int k8 = (half_k * 4 + kk) * 8;
                    unsigned int a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &sQ[q_row][k8 + q_col]);
                    ldmatrix_x2(b0, b1, &sK[k_row][k8 + k_col]);
                    mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
                }
                int c0 = nw * 8 + tid * 2;
                float (*dstS)[16] = half_k ? sS2 : sS;
                dstS[gid][c0] = accS[0];
                dstS[gid][c0 + 1] = accS[1];
                dstS[gid + 8][c0] = accS[2];
                dstS[gid + 8][c0 + 1] = accS[3];
            }
            __syncthreads();

            {
                float sc0 = r0_ok ? ((sS[r0][sm_c] + sS2[r0][sm_c]) * inv_sq_l2) : -1e30f;
                float sc1 = r1_ok ? ((sS[r1][sm_c] + sS2[r1][sm_c]) * inv_sq_l2) : -1e30f;
                float rm0 = sc0, rm1 = sc1;
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 8));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 4));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
                float mn0 = fmaxf(m0, rm0);
                float mn1 = fmaxf(m1, rm1);
                float w0_v = r0_ok ? exp2f(sc0 - mn0) : 0.0f;
                float w1_v = r1_ok ? exp2f(sc1 - mn1) : 0.0f;
                float rs0 = w0_v, rs1 = w1_v;
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 8);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 8);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 4);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 4);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
                if (sm_c == 0) {
                    float a0 = (rm0 > m0) ? exp2f(m0 - mn0) : 1.0f;
                    float a1 = (rm1 > m1) ? exp2f(m1 - mn1) : 1.0f;
                    if (r0_ok) { l0_r = l0_r * a0 + rs0; s_alpha[r0] = a0; }
                    if (r1_ok) { l1_r = l1_r * a1 + rs1; s_alpha[r1] = a1; }
                }
                m0 = mn0; m1 = mn1;
                int src_l = sm_hi + ((lane & 7) << 1);
                float p00 = __shfl_sync(0xFFFFFFFFu, w0_v, src_l);
                float p01 = __shfl_sync(0xFFFFFFFFu, w0_v, src_l + 1);
                float p10 = __shfl_sync(0xFFFFFFFFu, w1_v, src_l);
                float p11 = __shfl_sync(0xFFFFFFFFu, w1_v, src_l + 1);
                if (sm_c < 8) {
                    if (r0_ok) sP[r0][sm_c] = f32x2_to_f16x2(p00, p01);
                    if (r1_ok) sP[r1][sm_c] = f32x2_to_f16x2(p10, p11);
                }
            }

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 128 + threadIdx.x;
                int kt = idx >> 4;
                int c4 = idx & 15;
                int g = c4 >> 2;
                unsigned int sv = (unsigned int)sVsc_raw[cur][kt][g];
                unsigned int sv2 = sv | (sv << 16);
                unsigned int w = ((const unsigned int*)sVq_raw[cur][kt])[c4];
                uint4 qv;
                qv.x = q4_pair_to_f16x2(w,       w >> 4,  sv2);
                qv.y = q4_pair_to_f16x2(w >> 8,  w >> 12, sv2);
                qv.z = q4_pair_to_f16x2(w >> 16, w >> 20, sv2);
                qv.w = q4_pair_to_f16x2(w >> 24, w >> 28, sv2);
                *((uint4*)(&sKV[kt][c4 * 8])) = qv;
            }
            __syncthreads();

            float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
            float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
            unsigned int a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sP[q_row][q_col]);
            unsigned int b0, b1, b2, b3, b4, b5, b6, b7;
            ldmatrix_x4_trans(b0, b1, b2, b3, &sKV[q_row][v_col]);
            ldmatrix_x4_trans(b4, b5, b6, b7, &sKV[q_row][v_col + 16]);
            if (__any_sync(0xFFFFFFFFu, (ag0 != 1.0f) | (ag1 != 1.0f))) {
                accO[0][0] *= ag0; accO[0][1] *= ag0; accO[0][2] *= ag1; accO[0][3] *= ag1;
                accO[1][0] *= ag0; accO[1][1] *= ag0; accO[1][2] *= ag1; accO[1][3] *= ag1;
                accO[2][0] *= ag0; accO[2][1] *= ag0; accO[2][2] *= ag1; accO[2][3] *= ag1;
                accO[3][0] *= ag0; accO[3][1] *= ag0; accO[3][2] *= ag1; accO[3][3] *= ag1;
            }
            mma_m16n8k16_f16(accO[0][0], accO[0][1], accO[0][2], accO[0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_f16(accO[1][0], accO[1][1], accO[1][2], accO[1][3], a0, a1, a2, a3, b2, b3);
            mma_m16n8k16_f16(accO[2][0], accO[2][1], accO[2][2], accO[2][3], a0, a1, a2, a3, b4, b5);
            mma_m16n8k16_f16(accO[3][0], accO[3][1], accO[3][2], accO[3][3], a0, a1, a2, a3, b6, b7);

            if (p_nxt <= s_p_max) {
                cp_async_wait0();
                cur ^= 1;
            }
            __syncthreads();
        }
        for (; p0 <= s_p_max; p0 += 16) {
            int p_nxt = p0 + 16;
            if (p_nxt <= s_p_max) issue_raw_q4(cur ^ 1, p_nxt);

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 128 + threadIdx.x;
                int kt = idx >> 4;
                int c4 = idx & 15;
                int g = c4 >> 2;
                unsigned int sk = (unsigned int)sKsc_raw[cur][kt][g];
                unsigned int sk2 = sk | (sk << 16);
                unsigned int w = ((const unsigned int*)sKq_raw[cur][kt])[c4];
                uint4 qv;
                qv.x = q4_pair_to_f16x2(w,       w >> 4,  sk2);
                qv.y = q4_pair_to_f16x2(w >> 8,  w >> 12, sk2);
                qv.z = q4_pair_to_f16x2(w >> 16, w >> 20, sk2);
                qv.w = q4_pair_to_f16x2(w >> 24, w >> 28, sk2);
                *((uint4*)(&sKV[kt][c4 * 8])) = qv;
            }
            __syncthreads();

            {
                float accS[4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    int k8 = (half_k * 4 + kk) * 8;
                    unsigned int a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &sQ[q_row][k8 + q_col]);
                    ldmatrix_x2(b0, b1, &sK[k_row][k8 + k_col]);
                    mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
                }
                int c0 = nw * 8 + tid * 2;
                float (*dstS)[16] = half_k ? sS2 : sS;
                dstS[gid][c0] = accS[0];
                dstS[gid][c0 + 1] = accS[1];
                dstS[gid + 8][c0] = accS[2];
                dstS[gid + 8][c0 + 1] = accS[3];
            }
            __syncthreads();

            {
                float sc0 = -1e30f, sc1 = -1e30f;
                int p = p0 + sm_c;
                if (r0_ok) {
                    int pos = pos0 + t0 + r0;
                    int delta = pos - p;
                    if (p <= pos && p <= s_p_max && (!local_l || delta < N2_SLIDING_WINDOW)) {
                        float rpb_b = 0.0f;
                        if (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW) {
                            const float* rqp = rpb_q + ((t0 + r0) * N2_N_HEADS + head) * N2_RPB_RANK;
                            for (int l = 0; l < N2_RPB_RANK; ++l) rpb_b += rqp[l] * bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + delta]);
                        }
                        sc0 = (sS[r0][sm_c] + sS2[r0][sm_c]) * inv_sq_l2 + rpb_b * LOG2E;
                    }
                }
                if (r1_ok) {
                    int pos = pos0 + t0 + r1;
                    int delta = pos - p;
                    if (p <= pos && p <= s_p_max && (!local_l || delta < N2_SLIDING_WINDOW)) {
                        float rpb_b = 0.0f;
                        if (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW) {
                            const float* rqp = rpb_q + ((t0 + r1) * N2_N_HEADS + head) * N2_RPB_RANK;
                            for (int l = 0; l < N2_RPB_RANK; ++l) rpb_b += rqp[l] * bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + delta]);
                        }
                        sc1 = (sS[r1][sm_c] + sS2[r1][sm_c]) * inv_sq_l2 + rpb_b * LOG2E;
                    }
                }
                float rm0 = sc0, rm1 = sc1;
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 8));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 4));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
                float mn0 = fmaxf(m0, rm0);
                float mn1 = fmaxf(m1, rm1);
                float w0_v = (r0_ok && sc0 > -1e29f) ? exp2f(sc0 - mn0) : 0.0f;
                float w1_v = (r1_ok && sc1 > -1e29f) ? exp2f(sc1 - mn1) : 0.0f;
                float rs0 = w0_v, rs1 = w1_v;
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 8);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 8);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 4);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 4);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
                if (sm_c == 0) {
                    float a0 = (rm0 > m0) ? exp2f(m0 - mn0) : 1.0f;
                    float a1 = (rm1 > m1) ? exp2f(m1 - mn1) : 1.0f;
                    if (r0_ok) { l0_r = l0_r * a0 + rs0; s_alpha[r0] = a0; }
                    if (r1_ok) { l1_r = l1_r * a1 + rs1; s_alpha[r1] = a1; }
                }
                m0 = mn0; m1 = mn1;
                int src_l = sm_hi + ((lane & 7) << 1);
                float p00 = __shfl_sync(0xFFFFFFFFu, w0_v, src_l);
                float p01 = __shfl_sync(0xFFFFFFFFu, w0_v, src_l + 1);
                float p10 = __shfl_sync(0xFFFFFFFFu, w1_v, src_l);
                float p11 = __shfl_sync(0xFFFFFFFFu, w1_v, src_l + 1);
                if (sm_c < 8) {
                    if (r0_ok) sP[r0][sm_c] = f32x2_to_f16x2(p00, p01);
                    if (r1_ok) sP[r1][sm_c] = f32x2_to_f16x2(p10, p11);
                }
            }

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 128 + threadIdx.x;
                int kt = idx >> 4;
                int c4 = idx & 15;
                int g = c4 >> 2;
                unsigned int sv = (unsigned int)sVsc_raw[cur][kt][g];
                unsigned int sv2 = sv | (sv << 16);
                unsigned int w = ((const unsigned int*)sVq_raw[cur][kt])[c4];
                uint4 qv;
                qv.x = q4_pair_to_f16x2(w,       w >> 4,  sv2);
                qv.y = q4_pair_to_f16x2(w >> 8,  w >> 12, sv2);
                qv.z = q4_pair_to_f16x2(w >> 16, w >> 20, sv2);
                qv.w = q4_pair_to_f16x2(w >> 24, w >> 28, sv2);
                *((uint4*)(&sKV[kt][c4 * 8])) = qv;
            }
            __syncthreads();

            float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
            float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
            unsigned int a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sP[q_row][q_col]);
            unsigned int b0, b1, b2, b3, b4, b5, b6, b7;
            ldmatrix_x4_trans(b0, b1, b2, b3, &sKV[q_row][v_col]);
            ldmatrix_x4_trans(b4, b5, b6, b7, &sKV[q_row][v_col + 16]);
            if (__any_sync(0xFFFFFFFFu, (ag0 != 1.0f) | (ag1 != 1.0f))) {
                accO[0][0] *= ag0; accO[0][1] *= ag0; accO[0][2] *= ag1; accO[0][3] *= ag1;
                accO[1][0] *= ag0; accO[1][1] *= ag0; accO[1][2] *= ag1; accO[1][3] *= ag1;
                accO[2][0] *= ag0; accO[2][1] *= ag0; accO[2][2] *= ag1; accO[2][3] *= ag1;
                accO[3][0] *= ag0; accO[3][1] *= ag0; accO[3][2] *= ag1; accO[3][3] *= ag1;
            }
            mma_m16n8k16_f16(accO[0][0], accO[0][1], accO[0][2], accO[0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_f16(accO[1][0], accO[1][1], accO[1][2], accO[1][3], a0, a1, a2, a3, b2, b3);
            mma_m16n8k16_f16(accO[2][0], accO[2][1], accO[2][2], accO[2][3], a0, a1, a2, a3, b4, b5);
            mma_m16n8k16_f16(accO[3][0], accO[3][1], accO[3][2], accO[3][3], a0, a1, a2, a3, b6, b7);

            if (p_nxt <= s_p_max) {
                cp_async_wait0();
                cur ^= 1;
            }
            __syncthreads();
        }
        if (sm_c == 0) {
            if (r0_ok) { s_mw[r0] = m0; s_lw[r0] = l0_r; }
            if (r1_ok) { s_mw[r1] = m1; s_lw[r1] = l1_r; }
        }
        __syncthreads();
    }
    if (threadIdx.x < t_cnt) s_mw[threadIdx.x] *= LN2;
    __syncthreads();
#else
    for (int p0 = s_p_min; p0 <= s_p_max; p0 += 16) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 128 + threadIdx.x;
            int kt = idx >> 6;
            int d2 = idx & 63;
            int p = p0 + kt;
            if (p <= s_p_max) {
                int slot = local_l ? (p & N2_SLIDING_MASK) : p;
                int hs = slot * N2_N_KV_HEADS + kv_h;
                int g = d2 >> 4;
                float sk = fp16_to_f32(k_sc[hs * 4 + g]);
                float sv = fp16_to_f32(v_sc[hs * 4 + g]);
                unsigned char bk = k_q4[hs * 64 + d2];
                unsigned char bv = v_q4[hs * 64 + d2];
                sK[kt][d2] = f32x2_to_f16x2((float)((int)(bk & 15u) - 8) * sk, (float)((int)(bk >> 4) - 8) * sk);
                *((unsigned int*)(&sV[kt][d2 * 2])) = f32x2_to_f16x2((float)((int)(bv & 15u) - 8) * sv, (float)((int)(bv >> 4) - 8) * sv);
            } else {
                sK[kt][d2] = 0u;
                *((unsigned int*)(&sV[kt][d2 * 2])) = 0u;
            }
        }
        __syncthreads();

        if (wid < 2) {
            float accS[4] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int k8 = kk * 8;
                unsigned int a0 = sQ[gid][k8 + tid];
                unsigned int a1 = sQ[gid + 8][k8 + tid];
                unsigned int a2 = sQ[gid][k8 + tid + 4];
                unsigned int a3 = sQ[gid + 8][k8 + tid + 4];
                int c0 = wid * 8 + gid;
                unsigned int b0 = sK[c0][k8 + tid];
                unsigned int b1 = sK[c0][k8 + tid + 4];
                mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
            }
            int c0 = wid * 8 + tid * 2;
            sS[gid][c0] = accS[0];
            sS[gid][c0 + 1] = accS[1];
            sS[gid + 8][c0] = accS[2];
            sS[gid + 8][c0 + 1] = accS[3];
        }
        __syncthreads();

        for (int r = wid; r < t_cnt; r += 4) {
            int pos = pos0 + t0 + r;
            float sc = -1e30f;
            if (lane < 16) {
                int p = p0 + lane;
                int delta = pos - p;
                if (p <= pos && p <= s_p_max && (!local_l || delta < N2_SLIDING_WINDOW)) {
                    float rpb_b = 0.0f;
                    if (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW) {
                        for (int l = 0; l < N2_RPB_RANK; ++l) rpb_b += sRQ[r][l] * bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + delta]);
                    }
                    sc = sS[r][lane] * inv_sq + rpb_b;
                }
            }
            float rmax = sc;
            for (int off = 8; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            rmax = __shfl_sync(0xFFFFFFFFu, rmax, 0);

            float m_old = s_mw[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = expf(m_old - m_new);
            float w = (lane < 16 && sc > -1e29f) ? expf(sc - m_new) : 0.0f;
            float rsum = w;
            for (int off = 8; off >= 1; off >>= 1) rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
            rsum = __shfl_sync(0xFFFFFFFFu, rsum, 0);

            if (lane == 0) {
                s_mw[r] = m_new;
                s_lw[r] = s_lw[r] * alpha + rsum;
                s_alpha[r] = alpha;
            }
            float w0 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2);
            float w1 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2 + 1);
            if (lane < 8) {
                sP[r][lane] = f32x2_to_f16x2(w0, w1);
            }
        }
        __syncthreads();

        float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
        float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
        unsigned int a0 = sP[gid][tid];
        unsigned int a1 = sP[gid + 8][tid];
        unsigned int a2 = sP[gid][tid + 4];
        unsigned int a3 = sP[gid + 8][tid + 4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            accO[ni][0] *= ag0; accO[ni][1] *= ag0;
            accO[ni][2] *= ag1; accO[ni][3] *= ag1;
            int d = wid * 32 + ni * 8 + gid;
            int k0 = tid * 2;
            unsigned int b0 = (unsigned int)sV[k0][d] | ((unsigned int)sV[k0 + 1][d] << 16);
            unsigned int b1 = (unsigned int)sV[k0 + 8][d] | ((unsigned int)sV[k0 + 9][d] << 16);
            mma_m16n8k16_f16(accO[ni][0], accO[ni][1], accO[ni][2], accO[ni][3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }
#endif

    if (wid == 0 && tid == 0) {
        if (gid < t_cnt) {
            int pidx = ((t0 + gid) * N2_N_HEADS + head) * n_splits + sp;
            partial_m[pidx] = s_mw[gid];
            partial_l[pidx] = s_lw[gid];
        }
        if (gid + 8 < t_cnt) {
            int pidx = ((t0 + gid + 8) * N2_N_HEADS + head) * n_splits + sp;
            partial_m[pidx] = s_mw[gid + 8];
            partial_l[pidx] = s_lw[gid + 8];
        }
    }
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int d0 = wid * 32 + ni * 8 + tid * 2;
        if (gid < t_cnt) {
            int pidx = ((t0 + gid) * N2_N_HEADS + head) * n_splits + sp;
            partial_o[pidx * 128 + d0] = accO[ni][0];
            partial_o[pidx * 128 + d0 + 1] = accO[ni][1];
        }
        if (gid + 8 < t_cnt) {
            int pidx = ((t0 + gid + 8) * N2_N_HEADS + head) * n_splits + sp;
            partial_o[pidx * 128 + d0] = accO[ni][2];
            partial_o[pidx * 128 + d0 + 1] = accO[ni][3];
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128, 5) k_attn_prefill_mma_split_q8(
    const float* __restrict__ q,
    const signed char* __restrict__ k_q8, const unsigned short* __restrict__ k_sc,
    const signed char* __restrict__ v_q8, const unsigned short* __restrict__ v_sc,
    const float* __restrict__ rpb_q, const unsigned short* __restrict__ rpb_proj,
    const unsigned short* __restrict__ sink_w, const float* __restrict__ h_q,
    int pos0_val, int local_l, int B, const int* pos0_ptr,
    int n_splits, float* __restrict__ partial_m, float* __restrict__ partial_l, float* __restrict__ partial_o
) {
#if __CUDA_ARCH__ >= 750
    int pos0 = pos0_ptr ? *pos0_ptr : pos0_val;
    int head = blockIdx.x;
    int t0 = blockIdx.y * 16;
    int sp = blockIdx.z;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 16) t_cnt = 16;
    int kv_h = head / N2_GQA_RATIO;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;

#if __CUDA_ARCH__ >= 800
    // Total smem = 4352 + 4352 + 4096 + 4096 + 256 + 256 + 1024 + 1024 + 512 + 192 = 20,160 B -> 5 blocks/SM on sm_86!
    __shared__ __align__(16) unsigned int sQ[16][68];
    __shared__ __align__(16) unsigned short sKV[16][136];
    __shared__ __align__(16) signed char sKq_raw[2][16][128];
    __shared__ __align__(16) signed char sVq_raw[2][16][128];
    __shared__ __align__(8)  unsigned short sKsc_raw[2][16][4];
    __shared__ __align__(8)  unsigned short sVsc_raw[2][16][4];
    __shared__ float sS[16][16];
    __shared__ float sS2[16][16];
    __shared__ __align__(16) unsigned int sP[16][8];
    __shared__ float s_mw[16], s_lw[16], s_alpha[16];
#else
    __shared__ unsigned int sQ[16][68];
    __shared__ unsigned int sK[16][68];
    __shared__ unsigned short sV[16][136];
    __shared__ float sRQ[16][N2_RPB_RANK];
    __shared__ float sS[16][16];
    __shared__ unsigned int sP[16][8];
    __shared__ float s_mw[16], s_lw[16], s_alpha[16];
#endif

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 6;
        int d2 = idx & 63;
        if (qt < t_cnt) {
            const float2 qv = *((const float2*)(q + ((t0 + qt) * N2_N_HEADS + head) * N2_HEAD_DIM + d2 * 2));
            sQ[qt][d2] = f32x2_to_f16x2(qv.x, qv.y);
        } else {
            sQ[qt][d2] = 0u;
        }
    }
#if __CUDA_ARCH__ < 800
    for (int s = 0; s < 2; ++s) {
        int idx = s * 128 + threadIdx.x;
        int qt = idx >> 4;
        int l = idx & 15;
        sRQ[qt][l] = (qt < t_cnt) ? rpb_q[((t0 + qt) * N2_N_HEADS + head) * N2_RPB_RANK + l] : 0.0f;
    }
#endif
    if (sp == 0) {
        for (int qt = wid; qt < t_cnt; qt += 4) {
            float sp_s = 0.0f;
            if (sink_w) {
                const unsigned short* sw = sink_w + head * N2_HIDDEN;
                const float* hqt = h_q + (t0 + qt) * N2_HIDDEN;
                for (int c = lane; c < N2_HIDDEN; c += 32) sp_s += bf16_to_f32(sw[c]) * hqt[c];
            }
            sp_s = warp_sum(sp_s);
            if (lane == 0) { s_mw[qt] = sp_s; s_lw[qt] = 1.0f; }
        }
        if (threadIdx.x < 16 && threadIdx.x >= t_cnt) {
            s_mw[threadIdx.x] = -1e30f;
            s_lw[threadIdx.x] = 0.0f;
        }
    } else {
        if (threadIdx.x < 16) {
            s_mw[threadIdx.x] = -1e30f;
            s_lw[threadIdx.x] = 0.0f;
        }
    }
    __syncthreads();

    float accO[4][4] = {};
    int p_min = local_l ? max(0, (pos0 + t0) - N2_SLIDING_WINDOW + 1) : 0;
    int p_max = pos0 + t0 + t_cnt - 1;
    int n_tiles = (p_max - p_min + 1 + 15) >> 4;
    int tile_start = (n_tiles * sp) / n_splits;
    int tile_end = (n_tiles * (sp + 1)) / n_splits;
    int s_p_min = p_min + (tile_start << 4);
    int s_p_max = min(p_max, p_min + (tile_end << 4) - 1);
    const float inv_sq = N2_INV_SQRT_HD;

#if __CUDA_ARCH__ >= 800
    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    const float inv_sq_l2 = inv_sq * LOG2E;
    if (sp == 0 && threadIdx.x < t_cnt) s_mw[threadIdx.x] *= LOG2E;
    __syncthreads();
    if (s_p_min <= s_p_max) {
        auto issue_raw_q8_bulk = [&](int stg, int p_base) {
            int row = threadIdx.x >> 3;
            int c16 = threadIdx.x & 7;
            int p = p_base + row;
            int slot = local_l ? (p & N2_SLIDING_MASK) : p;
            int hs = slot * N2_N_KV_HEADS + kv_h;
            cp_async_16(&sKq_raw[stg][row][c16 * 16], k_q8 + hs * N2_HEAD_DIM + c16 * 16);
            cp_async_16(&sVq_raw[stg][row][c16 * 16], v_q8 + hs * N2_HEAD_DIM + c16 * 16);
            if (threadIdx.x < 32) {
                int srow = threadIdx.x & 15;
                int sp_p = p_base + srow;
                int sslot = local_l ? (sp_p & N2_SLIDING_MASK) : sp_p;
                int shs = sslot * N2_N_KV_HEADS + kv_h;
                if (threadIdx.x < 16) {
                    cp_async_8(&sKsc_raw[stg][srow][0], k_sc + shs * 4);
                } else {
                    cp_async_8(&sVsc_raw[stg][srow][0], v_sc + shs * 4);
                }
            }
            cp_async_commit();
        };
        auto issue_raw_q8 = [&](int stg, int p_base) {
            int row = threadIdx.x >> 3;
            int c16 = threadIdx.x & 7;
            int p = p_base + row;
            bool ok = (p <= s_p_max);
            int slot = ok ? (local_l ? (p & N2_SLIDING_MASK) : p) : 0;
            int hs = slot * N2_N_KV_HEADS + kv_h;
            cp_async_16_z(&sKq_raw[stg][row][c16 * 16], k_q8 + hs * N2_HEAD_DIM + c16 * 16, ok);
            cp_async_16_z(&sVq_raw[stg][row][c16 * 16], v_q8 + hs * N2_HEAD_DIM + c16 * 16, ok);
            if (threadIdx.x < 32) {
                int srow = threadIdx.x & 15;
                int sp_p = p_base + srow;
                bool sok = (sp_p <= s_p_max);
                int sslot = sok ? (local_l ? (sp_p & N2_SLIDING_MASK) : sp_p) : 0;
                int shs = sslot * N2_N_KV_HEADS + kv_h;
                if (threadIdx.x < 16) {
                    cp_async_8_z(&sKsc_raw[stg][srow][0], k_sc + shs * 4, sok);
                } else {
                    cp_async_8_z(&sVsc_raw[stg][srow][0], v_sc + shs * 4, sok);
                }
            }
            cp_async_commit();
        };

        unsigned int (*sK)[68] = (unsigned int (*)[68])sKV;
        int half_k = wid >> 1;
        int nw = wid & 1;
        int q_row = lane & 15;
        int q_col = (lane >> 4) << 2;
        int k_row = nw * 8 + (lane & 7);
        int k_col = ((lane >> 3) & 1) << 2;
        int v_col = wid * 32 + ((lane >> 4) << 3);
        int sm_c = lane & 15;
        int sm_hi = lane & 16;

        int cur = 0;
        issue_raw_q8(0, s_p_min);
        cp_async_wait0();
        __syncthreads();

        int bulk_limit = min(s_p_max, (pos0 + t0) - N2_SLIDING_WINDOW);
        int p0 = s_p_min;
        for (; p0 + 15 <= bulk_limit; p0 += 16) {
            int p_nxt = p0 + 16;
            if (p_nxt + 15 <= s_p_max) issue_raw_q8_bulk(cur ^ 1, p_nxt);
            else if (p_nxt <= s_p_max) issue_raw_q8(cur ^ 1, p_nxt);

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 128 + threadIdx.x;
                int kt = idx >> 4;
                int c8 = idx & 15;
                int g = c8 >> 2;
                float sk = fp16_to_f32(sKsc_raw[cur][kt][g]);
                const signed char* kp = &sKq_raw[cur][kt][c8 * 8];
                uint4 qv;
                qv.x = f32x2_to_f16x2((float)kp[0] * sk, (float)kp[1] * sk);
                qv.y = f32x2_to_f16x2((float)kp[2] * sk, (float)kp[3] * sk);
                qv.z = f32x2_to_f16x2((float)kp[4] * sk, (float)kp[5] * sk);
                qv.w = f32x2_to_f16x2((float)kp[6] * sk, (float)kp[7] * sk);
                *((uint4*)(&sKV[kt][c8 * 8])) = qv;
            }
            __syncthreads();

            {
                float accS[4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    int k8 = (half_k * 4 + kk) * 8;
                    unsigned int a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &sQ[q_row][k8 + q_col]);
                    ldmatrix_x2(b0, b1, &sK[k_row][k8 + k_col]);
                    mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
                }
                int c0 = nw * 8 + tid * 2;
                float (*dstS)[16] = half_k ? sS2 : sS;
                dstS[gid][c0] = accS[0];
                dstS[gid][c0 + 1] = accS[1];
                dstS[gid + 8][c0] = accS[2];
                dstS[gid + 8][c0 + 1] = accS[3];
            }
            __syncthreads();

            #pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                int r = wid + rb * 4 + (sm_hi ? 8 : 0);
                bool r_ok = (r < t_cnt);
                float sc = r_ok ? ((sS[r][sm_c] + sS2[r][sm_c]) * inv_sq_l2) : -1e30f;
                float rmax = sc;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                float m_old = r_ok ? s_mw[r] : -1e30f;
                float m_new = fmaxf(m_old, rmax);
                float alpha = exp2f(m_old - m_new);
                float w = r_ok ? exp2f(sc - m_new) : 0.0f;
                float rsum = w;
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                if (r_ok && sm_c == 0) {
                    s_mw[r] = m_new;
                    s_lw[r] = s_lw[r] * alpha + rsum;
                    s_alpha[r] = alpha;
                }
                int src_l = sm_hi + ((lane & 7) << 1);
                float w0 = __shfl_sync(0xFFFFFFFFu, w, src_l);
                float w1 = __shfl_sync(0xFFFFFFFFu, w, src_l + 1);
                if (r_ok && sm_c < 8) sP[r][sm_c] = f32x2_to_f16x2(w0, w1);
            }

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 128 + threadIdx.x;
                int kt = idx >> 4;
                int c8 = idx & 15;
                int g = c8 >> 2;
                float sv = fp16_to_f32(sVsc_raw[cur][kt][g]);
                const signed char* vp = &sVq_raw[cur][kt][c8 * 8];
                uint4 qv;
                qv.x = f32x2_to_f16x2((float)vp[0] * sv, (float)vp[1] * sv);
                qv.y = f32x2_to_f16x2((float)vp[2] * sv, (float)vp[3] * sv);
                qv.z = f32x2_to_f16x2((float)vp[4] * sv, (float)vp[5] * sv);
                qv.w = f32x2_to_f16x2((float)vp[6] * sv, (float)vp[7] * sv);
                *((uint4*)(&sKV[kt][c8 * 8])) = qv;
            }
            __syncthreads();

            float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
            float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
            unsigned int a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sP[q_row][q_col]);
            unsigned int b0, b1, b2, b3;
            ldmatrix_x4_trans(b0, b1, b2, b3, &sKV[q_row][v_col]);
            accO[0][0] *= ag0; accO[0][1] *= ag0; accO[0][2] *= ag1; accO[0][3] *= ag1;
            mma_m16n8k16_f16(accO[0][0], accO[0][1], accO[0][2], accO[0][3], a0, a1, a2, a3, b0, b1);
            accO[1][0] *= ag0; accO[1][1] *= ag0; accO[1][2] *= ag1; accO[1][3] *= ag1;
            mma_m16n8k16_f16(accO[1][0], accO[1][1], accO[1][2], accO[1][3], a0, a1, a2, a3, b2, b3);
            ldmatrix_x4_trans(b0, b1, b2, b3, &sKV[q_row][v_col + 16]);
            accO[2][0] *= ag0; accO[2][1] *= ag0; accO[2][2] *= ag1; accO[2][3] *= ag1;
            mma_m16n8k16_f16(accO[2][0], accO[2][1], accO[2][2], accO[2][3], a0, a1, a2, a3, b0, b1);
            accO[3][0] *= ag0; accO[3][1] *= ag0; accO[3][2] *= ag1; accO[3][3] *= ag1;
            mma_m16n8k16_f16(accO[3][0], accO[3][1], accO[3][2], accO[3][3], a0, a1, a2, a3, b2, b3);

            if (p_nxt <= s_p_max) {
                cp_async_wait0();
                cur ^= 1;
            }
            __syncthreads();
        }
        for (; p0 <= s_p_max; p0 += 16) {
            int p_nxt = p0 + 16;
            if (p_nxt <= s_p_max) issue_raw_q8(cur ^ 1, p_nxt);

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 128 + threadIdx.x;
                int kt = idx >> 4;
                int c8 = idx & 15;
                int g = c8 >> 2;
                float sk = fp16_to_f32(sKsc_raw[cur][kt][g]);
                const signed char* kp = &sKq_raw[cur][kt][c8 * 8];
                uint4 qv;
                qv.x = f32x2_to_f16x2((float)kp[0] * sk, (float)kp[1] * sk);
                qv.y = f32x2_to_f16x2((float)kp[2] * sk, (float)kp[3] * sk);
                qv.z = f32x2_to_f16x2((float)kp[4] * sk, (float)kp[5] * sk);
                qv.w = f32x2_to_f16x2((float)kp[6] * sk, (float)kp[7] * sk);
                *((uint4*)(&sKV[kt][c8 * 8])) = qv;
            }
            __syncthreads();

            {
                float accS[4] = {};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    int k8 = (half_k * 4 + kk) * 8;
                    unsigned int a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &sQ[q_row][k8 + q_col]);
                    ldmatrix_x2(b0, b1, &sK[k_row][k8 + k_col]);
                    mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
                }
                int c0 = nw * 8 + tid * 2;
                float (*dstS)[16] = half_k ? sS2 : sS;
                dstS[gid][c0] = accS[0];
                dstS[gid][c0 + 1] = accS[1];
                dstS[gid + 8][c0] = accS[2];
                dstS[gid + 8][c0 + 1] = accS[3];
            }
            __syncthreads();

            #pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                int r = wid + rb * 4 + (sm_hi ? 8 : 0);
                bool r_ok = (r < t_cnt);
                float sc = -1e30f;
                if (r_ok) {
                    int pos = pos0 + t0 + r;
                    int p = p0 + sm_c;
                    int delta = pos - p;
                    if (p <= pos && p <= s_p_max && (!local_l || delta < N2_SLIDING_WINDOW)) {
                        float rpb_b = 0.0f;
                        if (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW) {
                            const float* rqp = rpb_q + ((t0 + r) * N2_N_HEADS + head) * N2_RPB_RANK;
                            for (int l = 0; l < N2_RPB_RANK; ++l) rpb_b += rqp[l] * bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + delta]);
                        }
                        sc = (sS[r][sm_c] + sS2[r][sm_c]) * inv_sq_l2 + rpb_b * LOG2E;
                    }
                }
                float rmax = sc;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                float m_old = r_ok ? s_mw[r] : -1e30f;
                float m_new = fmaxf(m_old, rmax);
                float alpha = exp2f(m_old - m_new);
                float w = (r_ok && sc > -1e29f) ? exp2f(sc - m_new) : 0.0f;
                float rsum = w;
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                if (r_ok && sm_c == 0) {
                    s_mw[r] = m_new;
                    s_lw[r] = s_lw[r] * alpha + rsum;
                    s_alpha[r] = alpha;
                }
                int src_l = sm_hi + ((lane & 7) << 1);
                float w0 = __shfl_sync(0xFFFFFFFFu, w, src_l);
                float w1 = __shfl_sync(0xFFFFFFFFu, w, src_l + 1);
                if (r_ok && sm_c < 8) sP[r][sm_c] = f32x2_to_f16x2(w0, w1);
            }

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int idx = s * 128 + threadIdx.x;
                int kt = idx >> 4;
                int c8 = idx & 15;
                int g = c8 >> 2;
                float sv = fp16_to_f32(sVsc_raw[cur][kt][g]);
                const signed char* vp = &sVq_raw[cur][kt][c8 * 8];
                uint4 qv;
                qv.x = f32x2_to_f16x2((float)vp[0] * sv, (float)vp[1] * sv);
                qv.y = f32x2_to_f16x2((float)vp[2] * sv, (float)vp[3] * sv);
                qv.z = f32x2_to_f16x2((float)vp[4] * sv, (float)vp[5] * sv);
                qv.w = f32x2_to_f16x2((float)vp[6] * sv, (float)vp[7] * sv);
                *((uint4*)(&sKV[kt][c8 * 8])) = qv;
            }
            __syncthreads();

            float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
            float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
            unsigned int a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sP[q_row][q_col]);
            unsigned int b0, b1, b2, b3;
            ldmatrix_x4_trans(b0, b1, b2, b3, &sKV[q_row][v_col]);
            accO[0][0] *= ag0; accO[0][1] *= ag0; accO[0][2] *= ag1; accO[0][3] *= ag1;
            mma_m16n8k16_f16(accO[0][0], accO[0][1], accO[0][2], accO[0][3], a0, a1, a2, a3, b0, b1);
            accO[1][0] *= ag0; accO[1][1] *= ag0; accO[1][2] *= ag1; accO[1][3] *= ag1;
            mma_m16n8k16_f16(accO[1][0], accO[1][1], accO[1][2], accO[1][3], a0, a1, a2, a3, b2, b3);
            ldmatrix_x4_trans(b0, b1, b2, b3, &sKV[q_row][v_col + 16]);
            accO[2][0] *= ag0; accO[2][1] *= ag0; accO[2][2] *= ag1; accO[2][3] *= ag1;
            mma_m16n8k16_f16(accO[2][0], accO[2][1], accO[2][2], accO[2][3], a0, a1, a2, a3, b0, b1);
            accO[3][0] *= ag0; accO[3][1] *= ag0; accO[3][2] *= ag1; accO[3][3] *= ag1;
            mma_m16n8k16_f16(accO[3][0], accO[3][1], accO[3][2], accO[3][3], a0, a1, a2, a3, b2, b3);

            if (p_nxt <= s_p_max) {
                cp_async_wait0();
                cur ^= 1;
            }
            __syncthreads();
        }
    }
    if (threadIdx.x < t_cnt) s_mw[threadIdx.x] *= LN2;
    __syncthreads();
#else
    for (int p0 = s_p_min; p0 <= s_p_max; p0 += 16) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 128 + threadIdx.x;
            int kt = idx >> 6;
            int d2 = idx & 63;
            int p = p0 + kt;
            if (p <= s_p_max) {
                int slot = local_l ? (p & N2_SLIDING_MASK) : p;
                int hs = slot * N2_N_KV_HEADS + kv_h;
                int g = d2 >> 4;
                float sk = fp16_to_f32(k_sc[hs * 4 + g]);
                float sv = fp16_to_f32(v_sc[hs * 4 + g]);
                const signed char* kp = k_q8 + hs * N2_HEAD_DIM + d2 * 2;
                const signed char* vp = v_q8 + hs * N2_HEAD_DIM + d2 * 2;
                sK[kt][d2] = f32x2_to_f16x2((float)kp[0] * sk, (float)kp[1] * sk);
                *((unsigned int*)(&sV[kt][d2 * 2])) = f32x2_to_f16x2((float)vp[0] * sv, (float)vp[1] * sv);
            } else {
                sK[kt][d2] = 0u;
                *((unsigned int*)(&sV[kt][d2 * 2])) = 0u;
            }
        }
        __syncthreads();

        if (wid < 2) {
            float accS[4] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int k8 = kk * 8;
                unsigned int a0 = sQ[gid][k8 + tid];
                unsigned int a1 = sQ[gid + 8][k8 + tid];
                unsigned int a2 = sQ[gid][k8 + tid + 4];
                unsigned int a3 = sQ[gid + 8][k8 + tid + 4];
                int c0 = wid * 8 + gid;
                unsigned int b0 = sK[c0][k8 + tid];
                unsigned int b1 = sK[c0][k8 + tid + 4];
                mma_m16n8k16_f16(accS[0], accS[1], accS[2], accS[3], a0, a1, a2, a3, b0, b1);
            }
            int c0 = wid * 8 + tid * 2;
            sS[gid][c0] = accS[0];
            sS[gid][c0 + 1] = accS[1];
            sS[gid + 8][c0] = accS[2];
            sS[gid + 8][c0 + 1] = accS[3];
        }
        __syncthreads();

        for (int r = wid; r < t_cnt; r += 4) {
            int pos = pos0 + t0 + r;
            float sc = -1e30f;
            if (lane < 16) {
                int p = p0 + lane;
                int delta = pos - p;
                if (p <= pos && p <= s_p_max && (!local_l || delta < N2_SLIDING_WINDOW)) {
                    float rpb_b = 0.0f;
                    if (rpb_proj && delta >= 0 && delta < N2_SLIDING_WINDOW) {
                        for (int l = 0; l < N2_RPB_RANK; ++l) rpb_b += sRQ[r][l] * bf16_to_f32(rpb_proj[l * N2_SLIDING_WINDOW + delta]);
                    }
                    sc = sS[r][lane] * inv_sq + rpb_b;
                }
            }
            float rmax = sc;
            for (int off = 8; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            rmax = __shfl_sync(0xFFFFFFFFu, rmax, 0);

            float m_old = s_mw[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = expf(m_old - m_new);
            float w = (lane < 16 && sc > -1e29f) ? expf(sc - m_new) : 0.0f;
            float rsum = w;
            for (int off = 8; off >= 1; off >>= 1) rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, off);
            rsum = __shfl_sync(0xFFFFFFFFu, rsum, 0);

            if (lane == 0) {
                s_mw[r] = m_new;
                s_lw[r] = s_lw[r] * alpha + rsum;
                s_alpha[r] = alpha;
            }
            float w0 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2);
            float w1 = __shfl_sync(0xFFFFFFFFu, w, (lane & 7) * 2 + 1);
            if (lane < 8) {
                sP[r][lane] = f32x2_to_f16x2(w0, w1);
            }
        }
        __syncthreads();

        float ag0 = (gid < t_cnt) ? s_alpha[gid] : 1.0f;
        float ag1 = (gid + 8 < t_cnt) ? s_alpha[gid + 8] : 1.0f;
        unsigned int a0 = sP[gid][tid];
        unsigned int a1 = sP[gid + 8][tid];
        unsigned int a2 = sP[gid][tid + 4];
        unsigned int a3 = sP[gid + 8][tid + 4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            accO[ni][0] *= ag0; accO[ni][1] *= ag0;
            accO[ni][2] *= ag1; accO[ni][3] *= ag1;
            int d = wid * 32 + ni * 8 + gid;
            int k0 = tid * 2;
            unsigned int b0 = (unsigned int)sV[k0][d] | ((unsigned int)sV[k0 + 1][d] << 16);
            unsigned int b1 = (unsigned int)sV[k0 + 8][d] | ((unsigned int)sV[k0 + 9][d] << 16);
            mma_m16n8k16_f16(accO[ni][0], accO[ni][1], accO[ni][2], accO[ni][3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }
#endif

    if (wid == 0 && tid == 0) {
        if (gid < t_cnt) {
            int pidx = ((t0 + gid) * N2_N_HEADS + head) * n_splits + sp;
            partial_m[pidx] = s_mw[gid];
            partial_l[pidx] = s_lw[gid];
        }
        if (gid + 8 < t_cnt) {
            int pidx = ((t0 + gid + 8) * N2_N_HEADS + head) * n_splits + sp;
            partial_m[pidx] = s_mw[gid + 8];
            partial_l[pidx] = s_lw[gid + 8];
        }
    }
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int d0 = wid * 32 + ni * 8 + tid * 2;
        if (gid < t_cnt) {
            int pidx = ((t0 + gid) * N2_N_HEADS + head) * n_splits + sp;
            partial_o[pidx * 128 + d0] = accO[ni][0];
            partial_o[pidx * 128 + d0 + 1] = accO[ni][1];
        }
        if (gid + 8 < t_cnt) {
            int pidx = ((t0 + gid + 8) * N2_N_HEADS + head) * n_splits + sp;
            partial_o[pidx * 128 + d0] = accO[ni][2];
            partial_o[pidx * 128 + d0 + 1] = accO[ni][3];
        }
    }
#endif
}

extern "C" __global__ void k_ogate_mul(float* attn_out, const float* o_gate, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) attn_out[i] *= sigmoid_f(o_gate[i]);
}

extern "C" __global__ void k_add_f32(float* dst, const float* src, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

extern "C" __global__ void k_moe_topk(
    const float* __restrict__ gate_logits, const float* __restrict__ ebias,
    int* __restrict__ exp_ids, float* __restrict__ exp_w, int B
) {
    int t = blockIdx.x;
    int e = threadIdx.x; // 128 threads = 4 warps
    int wid = e >> 5, lane = e & 31;
    __shared__ float sig[N2_N_EXPERTS], wval[N2_N_EXPERTS / 32];
    __shared__ int widx[4], chosen[N2_TOP_K];
    float gl = gate_logits[t * N2_N_EXPERTS + e];
    float sg = sigmoid_f(gl);
    sig[e] = sg;
    float my_sc = sg + (ebias ? ebias[e] : 0.0f);

    for (int ki = 0; ki < N2_TOP_K; ++ki) {
        float v = my_sc;
        int idx = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { wval[wid] = v; widx[wid] = idx; }
        __syncthreads();
        if (e == 0) {
            float bv = wval[0]; int bi = widx[0];
            for (int w = 1; w < (N2_N_EXPERTS / 32); ++w) {
                if (wval[w] > bv || (wval[w] == bv && widx[w] < bi)) { bv = wval[w]; bi = widx[w]; }
            }
            chosen[ki] = bi;
        }
        __syncthreads();
        if (e == chosen[ki]) my_sc = -1e30f;
    }
    if (e < N2_TOP_K) {
        float wsum = 0.0f;
        for (int ki = 0; ki < N2_TOP_K; ++ki) wsum += sig[chosen[ki]];
        int ei = chosen[e];
        exp_ids[t * N2_TOP_K + e] = ei;
        exp_w[t * N2_TOP_K + e] = (sig[ei] / (wsum + 1e-9f)) * (float)(N2_TOP_K);
    }
}

extern "C" __global__ void k_moe_bucket(
    const int* __restrict__ exp_ids, int B,
    int* __restrict__ bucket_cnt, int* __restrict__ bucket_off,
    int* __restrict__ bucket_t, int* __restrict__ bucket_ki,
    int* __restrict__ active_exps, int max_active
) {
    int e = threadIdx.x; // 128 threads
    int total = B * N2_TOP_K;
    int cnt = 0;
    for (int i = 0; i < total; ++i) if (exp_ids[i] == e) ++cnt;
    bucket_cnt[e] = cnt;
    __shared__ int s_cnt[N2_N_EXPERTS], s_off[N2_N_EXPERTS];
    s_cnt[e] = cnt;
    __syncthreads();
    if (e == 0) {
        int acc = 0, na = 0;
        for (int j = 0; j < N2_N_EXPERTS; ++j) {
            s_off[j] = acc;
            acc += s_cnt[j];
            if (s_cnt[j] > 0 && na < max_active) active_exps[na++] = j;
        }
        for (int j = na; j < max_active; ++j) active_exps[j] = -1;
    }
    __syncthreads();
    int off = s_off[e];
    bucket_off[e] = off;
    int cur = off;
    for (int i = 0; i < total; ++i) {
        if (exp_ids[i] == e) {
            #if N2_TOP_K == 8
            bucket_t[cur] = i >> 3;
            bucket_ki[cur] = i & 7;
            #else
            bucket_t[cur] = i / N2_TOP_K;
            bucket_ki[cur] = i % N2_TOP_K;
            #endif
            ++cur;
        }
    }
}

extern "C" __global__ void k_moe_gu_mma_fused(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned short* __restrict__ alpha, const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ x_q8, const float* __restrict__ x_sc,
    const int* __restrict__ active_exps,
    const int* __restrict__ bucket_cnt, const int* __restrict__ bucket_off,
    const int* __restrict__ bucket_t, const int* __restrict__ bucket_ki,
    float* __restrict__ hmid
) {
#if __CUDA_ARCH__ >= 750
    // grid: (36, max_nt, max_act), block: 256 (8 warps: 2x4 of 16x16 -> 32 rows x 64 tokens)
    int e = active_exps[blockIdx.z];
    if (e < 0) return;
    int M = bucket_cnt[e];
    int n0 = blockIdx.y * 64;
    if (n0 >= M) return;
    int m_cnt = M - n0;
    if (m_cnt > 64) m_cnt = 64;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = wid >> 2; // 0..1 (16 rows each)
    int wn = wid & 3;  // 0..3 (16 tokens each)
    int row0 = blockIdx.x * 32;
    int off0 = bucket_off[e] + n0;

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    for (int i = threadIdx.x; i < N2_HYB_LUT_U32; i += blockDim.x) s_lut[i] = exp_lut_u32[i];

    __shared__ int s_ts[64];
    __shared__ float s_sc[64];
    __shared__ int s_ki[64];
    if (threadIdx.x < m_cnt) {
        int t = bucket_t[off0 + threadIdx.x];
        s_ts[threadIdx.x] = t;
        s_sc[threadIdx.x] = x_sc[t];
        s_ki[threadIdx.x] = bucket_ki[off0 + threadIdx.x];
    }
    __syncthreads();

    __shared__ unsigned int sAg[32][144];
    __shared__ unsigned int sAu[32][144];
    __shared__ unsigned int sB[64][16];

    int r = (int)rates[e];
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * 4ull;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * 2304ull * row_bytes;

    int acc_g[2][4] = {};
    int acc_u[2][4] = {};
    int gid = lane >> 2;
    int tid = lane & 3;

    for (int ti = 0; ti < 4; ++ti) {
        for (int rb = 0; rb < 32; rb += 8) {
            int row = row0 + rb + wid;
            const unsigned char* __restrict__ rp_g = exp_p + (unsigned long long)row * row_bytes + (unsigned long long)ti * tile_bytes;
            const unsigned char* __restrict__ rp_u = exp_p + (unsigned long long)(row + N2_INTER_DIM) * row_bytes + (unsigned long long)ti * tile_bytes;
            unsigned int wg0, wg1, wu0, wu1;
            trellis_load_warp(rp_g, nbytes, lane, wg0, wg1);
            trellis_load_warp(rp_u, nbytes, lane, wu0, wu1);
            for (int st = lane; st < 160; st += 32) {
                int st_clamped = (st < 144) ? st : 0;
                unsigned short sg = trellis_state_warp(wg0, wg1, r, total_bits, st_clamped);
                unsigned short su = trellis_state_warp(wu0, wu1, r, total_bits, st_clamped);
                if (st < 144) {
                    sAg[rb + wid][st] = (unsigned int)decode_hyb_i8(s_lut, sg);
                    sAu[rb + wid][st] = (unsigned int)decode_hyb_i8(s_lut, su);
                }
            }
        }
        __syncthreads();

        int tile_c0 = ti * 144;
        for (int k0 = 0; k0 < 144; k0 += 16) {
            // Load sB[64][16] (256 threads x 4 = 1024)
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int idx = s * 256 + threadIdx.x;
                int rn = idx >> 4;
                int rk = idx & 15;
                sB[rn][rk] = (rn < m_cnt) ? (unsigned int)x_q8[(unsigned long long)s_ts[rn] * 576 + tile_c0 + k0 + rk] : 0u;
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                int k8 = k0 + kk * 8;
                int bk8 = kk * 8;
                int r0 = wm * 16 + gid;
                unsigned int ag0 = sAg[r0][k8 + tid],     ag1 = sAg[r0 + 8][k8 + tid];
                unsigned int ag2 = sAg[r0][k8 + tid + 4], ag3 = sAg[r0 + 8][k8 + tid + 4];
                unsigned int au0 = sAu[r0][k8 + tid],     au1 = sAu[r0 + 8][k8 + tid];
                unsigned int au2 = sAu[r0][k8 + tid + 4], au3 = sAu[r0 + 8][k8 + tid + 4];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int c0 = wn * 16 + ni * 8 + gid;
                    unsigned int b0 = sB[c0][bk8 + tid];
                    unsigned int b1 = sB[c0][bk8 + tid + 4];
                    mma_m16n8k32_s8(acc_g[ni][0], acc_g[ni][1], acc_g[ni][2], acc_g[ni][3], ag0, ag1, ag2, ag3, b0, b1);
                    mma_m16n8k32_s8(acc_u[ni][0], acc_u[ni][1], acc_u[ni][2], acc_u[ni][3], au0, au1, au2, au3, b0, b1);
                }
            }
            __syncthreads();
        }
    }

    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;
    int r0 = row0 + wm * 16 + gid;
    int r1 = r0 + 8;
    float ag0 = fp16_to_f32(exp_a[r0]) * 0.027777777777777776f;
    float au0 = fp16_to_f32(exp_a[r0 + N2_INTER_DIM]) * 0.027777777777777776f;
    float ag1 = fp16_to_f32(exp_a[r1]) * 0.027777777777777776f;
    float au1 = fp16_to_f32(exp_a[r1 + N2_INTER_DIM]) * 0.027777777777777776f;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int c0 = wn * 16 + ni * 8 + tid * 2;
        int c1 = c0 + 1;
        if (c0 < m_cnt) {
            float sc0 = s_sc[c0];
            int slot0 = s_ts[c0] * 8 + s_ki[c0];
            float gr0 = (float)acc_g[ni][0] * (ag0 * sc0), ur0 = (float)acc_u[ni][0] * (au0 * sc0);
            hmid[slot0 * N2_INTER_DIM + r0] = (tanhf(gr0 * 0.25f) * 4.0f * sigmoid_f(gr0)) * (tanhf(ur0 * 0.04f) * 25.0f);
            float gr1 = (float)acc_g[ni][2] * (ag1 * sc0), ur1 = (float)acc_u[ni][2] * (au1 * sc0);
            hmid[slot0 * N2_INTER_DIM + r1] = (tanhf(gr1 * 0.25f) * 4.0f * sigmoid_f(gr1)) * (tanhf(ur1 * 0.04f) * 25.0f);
        }
        if (c1 < m_cnt) {
            float sc1 = s_sc[c1];
            int slot1 = s_ts[c1] * 8 + s_ki[c1];
            float gr0 = (float)acc_g[ni][1] * (ag0 * sc1), ur0 = (float)acc_u[ni][1] * (au0 * sc1);
            hmid[slot1 * N2_INTER_DIM + r0] = (tanhf(gr0 * 0.25f) * 4.0f * sigmoid_f(gr0)) * (tanhf(ur0 * 0.04f) * 25.0f);
            float gr1 = (float)acc_g[ni][3] * (ag1 * sc1), ur1 = (float)acc_u[ni][3] * (au1 * sc1);
            hmid[slot1 * N2_INTER_DIM + r1] = (tanhf(gr1 * 0.25f) * 4.0f * sigmoid_f(gr1)) * (tanhf(ur1 * 0.04f) * 25.0f);
        }
    }
#endif
}

extern "C" __global__ void k_moe_dn_mma_fused(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned short* __restrict__ alpha, const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ h_q8, const float* __restrict__ h_sc,
    const int* __restrict__ active_exps,
    const int* __restrict__ bucket_cnt, const int* __restrict__ bucket_off,
    const int* __restrict__ bucket_t, const int* __restrict__ bucket_ki,
    float* __restrict__ exp_outs
) {
#if __CUDA_ARCH__ >= 750
    // grid: (72, max_nt, max_act), block: 256 (8 warps: 2x4 of 16x16 -> 32 rows x 64 tokens)
    int e = active_exps[blockIdx.z];
    if (e < 0) return;
    int M = bucket_cnt[e];
    int n0 = blockIdx.y * 64;
    if (n0 >= M) return;
    int m_cnt = M - n0;
    if (m_cnt > 64) m_cnt = 64;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = wid >> 2;
    int wn = wid & 3;
    int row0 = blockIdx.x * 32;
    int off0 = bucket_off[e] + n0;

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    for (int i = threadIdx.x; i < N2_HYB_LUT_U32; i += blockDim.x) s_lut[i] = exp_lut_u32[i];

    __shared__ int s_slots[64];
    __shared__ float s_sc[64];
    if (threadIdx.x < m_cnt) {
        int slot = bucket_t[off0 + threadIdx.x] * N2_TOP_K + bucket_ki[off0 + threadIdx.x];
        s_slots[threadIdx.x] = slot;
        s_sc[threadIdx.x] = h_sc[slot];
    }
    __syncthreads();

    __shared__ unsigned int sAd[32][144];
    __shared__ unsigned int sB[64][16];

    int r = (int)rates[e];
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * 2ull;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * 2304ull * row_bytes;

    int acc[2][4] = {};
    int gid = lane >> 2;
    int tid = lane & 3;

    for (int ti = 0; ti < 2; ++ti) {
        for (int rb = 0; rb < 32; rb += 8) {
            int row = row0 + rb + wid;
            const unsigned char* __restrict__ rp_d = exp_p + (unsigned long long)row * row_bytes + (unsigned long long)ti * tile_bytes;
            unsigned int wd0, wd1;
            trellis_load_warp(rp_d, nbytes, lane, wd0, wd1);
            for (int st = lane; st < 160; st += 32) {
                int st_clamped = (st < 144) ? st : 0;
                unsigned short sd = trellis_state_warp(wd0, wd1, r, total_bits, st_clamped);
                if (st < 144) sAd[rb + wid][st] = (unsigned int)decode_hyb_i8(s_lut, sd);
            }
        }
        __syncthreads();

        int tile_c0 = ti * 144;
        for (int k0 = 0; k0 < 144; k0 += 16) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int idx = s * 256 + threadIdx.x;
                int rn = idx >> 4;
                int rk = idx & 15;
                sB[rn][rk] = (rn < m_cnt) ? (unsigned int)h_q8[(unsigned long long)s_slots[rn] * 288 + tile_c0 + k0 + rk] : 0u;
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                int k8 = k0 + kk * 8;
                int bk8 = kk * 8;
                int r0 = wm * 16 + gid;
                unsigned int ad0 = sAd[r0][k8 + tid],     ad1 = sAd[r0 + 8][k8 + tid];
                unsigned int ad2 = sAd[r0][k8 + tid + 4], ad3 = sAd[r0 + 8][k8 + tid + 4];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int c0 = wn * 16 + ni * 8 + gid;
                    unsigned int b0 = sB[c0][bk8 + tid];
                    unsigned int b1 = sB[c0][bk8 + tid + 4];
                    mma_m16n8k32_s8(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], ad0, ad1, ad2, ad3, b0, b1);
                }
            }
            __syncthreads();
        }
    }

    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;
    int r0 = row0 + wm * 16 + gid;
    int r1 = r0 + 8;
    float ad0 = fp16_to_f32(exp_a[r0]) * 0.027777777777777776f;
    float ad1 = fp16_to_f32(exp_a[r1]) * 0.027777777777777776f;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int c0 = wn * 16 + ni * 8 + tid * 2;
        int c1 = c0 + 1;
        if (c0 < m_cnt) {
            float sc0 = s_sc[c0];
            int slot0 = s_slots[c0];
            exp_outs[slot0 * N2_HIDDEN + r0] = (float)acc[ni][0] * (ad0 * sc0);
            exp_outs[slot0 * N2_HIDDEN + r1] = (float)acc[ni][2] * (ad1 * sc0);
        }
        if (c1 < m_cnt) {
            float sc1 = s_sc[c1];
            int slot1 = s_slots[c1];
            exp_outs[slot1 * N2_HIDDEN + r0] = (float)acc[ni][1] * (ad0 * sc1);
            exp_outs[slot1 * N2_HIDDEN + r1] = (float)acc[ni][3] * (ad1 * sc1);
        }
    }
#endif
}

__device__ __forceinline__ unsigned int trellis_load_be_fast(
    const unsigned char* __restrict__ packed, int nbytes, int wi
) {
    int b = wi << 2;
    if (b + 3 < nbytes) {
        if ((((unsigned long long)(packed + b)) & 3ull) == 0ull) {
            return __byte_perm(*reinterpret_cast<const unsigned int*>(packed + b), 0u, 0x0123u);
        }
        unsigned int lo = *(const unsigned short*)(packed + b);
        unsigned int hi = *(const unsigned short*)(packed + b + 2);
        return __byte_perm(lo | (hi << 16), 0u, 0x0123u);
    }
    if (b >= nbytes + 4) return 0u;
    int i0 = (b + 0 < nbytes) ? (b + 0) : (b + 0 - nbytes);
    int i1 = (b + 1 < nbytes) ? (b + 1) : (b + 1 - nbytes);
    int i2 = (b + 2 < nbytes) ? (b + 2) : (b + 2 - nbytes);
    int i3 = (b + 3 < nbytes) ? (b + 3) : (b + 3 - nbytes);
    return ((unsigned int)packed[i0] << 24) | ((unsigned int)packed[i1] << 16) |
           ((unsigned int)packed[i2] << 8) | (unsigned int)packed[i3];
}

__device__ __forceinline__ void trellis_load_warp_fast(
    const unsigned char* __restrict__ packed, int nbytes, int lane,
    unsigned int& w0, unsigned int& w1
) {
    w0 = trellis_load_be_fast(packed, nbytes, lane);
    w1 = (nbytes > 124 && lane < 8) ? trellis_load_be_fast(packed, nbytes, 32 + lane) : 0u;
}

__device__ __forceinline__ unsigned short trellis_state_warp_r124(
    unsigned int w0, int r, int total_bits, int t
) {
    int bit = t * r - (16 - r);
    if (bit < 0) bit += total_bits;
    int wi = bit >> 5;
    unsigned int lo = __shfl_sync(0xFFFFFFFFu, w0, wi);
    unsigned int hi = __shfl_sync(0xFFFFFFFFu, w0, (wi + 1) & 31);
    return (unsigned short)(__funnelshift_l(hi, lo, bit & 31) >> 16);
}

__device__ __forceinline__ int decode_hyb_i8_fast(
    const unsigned int* s_lut_u32, unsigned short state
) {
    unsigned short m = mix16_bijective(state);
    unsigned int pack = s_lut_u32[m & 1023u];
    unsigned int rot = __funnelshift_r(pack, pack, ((m >> 14) & 3u) << 3);
    unsigned int s = (m >> 10) & 15u;
    unsigned int nm = ((s & 1u) | ((s & 2u) << 7) | ((s & 4u) << 14) | ((s & 8u) << 21)) * 0xFFu;
    unsigned int nz = ((((rot & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | rot) >> 7) & 0x01010101u;
    unsigned int eff_nm = nm & (nz * 0xFFu);
    return (int)((rot ^ eff_nm) + (eff_nm & 0x01010101u));
}

extern "C" __global__ void k_dequant_hyb_batch(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ bucket_cnt,
    int e_base, int rows_e, int n_tiles,
    int* __restrict__ w_i8_out
) {
    // grid: (rows_e / 8, 16, n_tiles), block: 256 (8 warps)
    int e = e_base + blockIdx.y;
    if (e >= N2_N_EXPERTS || bucket_cnt[e] == 0) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    int ti = blockIdx.z;

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x] = reinterpret_cast<const uint4*>(exp_lut_u32)[threadIdx.x];
    __syncthreads();
    if (row >= rows_e) return;

    int r = (int)rates[e];
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * (unsigned long long)n_tiles;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * (unsigned long long)rows_e * row_bytes;
    const unsigned char* __restrict__ rp = exp_p + (unsigned long long)row * row_bytes + (unsigned long long)ti * tile_bytes;

    unsigned int w0, w1;
    trellis_load_warp_fast(rp, nbytes, lane, w0, w1);

    int cols_i32 = n_tiles * 144;
    int* __restrict__ dst = w_i8_out + ((unsigned long long)blockIdx.y * rows_e + row) * cols_i32 + ti * 144;
    if (nbytes <= 124) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int st = it * 32 + lane;
            dst[st] = decode_hyb_i8_fast(s_lut, trellis_state_warp_r124(w0, r, total_bits, st));
        }
        int st_c = (lane < 16) ? (128 + lane) : 0;
        unsigned short s = trellis_state_warp_r124(w0, r, total_bits, st_c);
        if (lane < 16) dst[st_c] = decode_hyb_i8_fast(s_lut, s);
    } else {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int st = it * 32 + lane;
            dst[st] = decode_hyb_i8_fast(s_lut, trellis_state_warp(w0, w1, r, total_bits, st));
        }
        int st_c = (lane < 16) ? (128 + lane) : 0;
        unsigned short s = trellis_state_warp(w0, w1, r, total_bits, st_c);
        if (lane < 16) dst[st_c] = decode_hyb_i8_fast(s_lut, s);
    }
}

extern "C" __global__ void k_moe_gu_mma(
    const int* __restrict__ w_i8_batch, const unsigned short* __restrict__ alpha,
    const int* __restrict__ x_q8, const float* __restrict__ x_sc,
    const int* __restrict__ bucket_cnt, const int* __restrict__ bucket_off,
    const int* __restrict__ bucket_t, const int* __restrict__ bucket_ki,
    int e_base, float* __restrict__ hmid
) {
#if __CUDA_ARCH__ >= 750
    // grid: (18, max_n_tiles, 16), block: 128 (4 warps: 2x2 of 32x16 -> 64 rows x 32 tokens)
    int e = e_base + blockIdx.z;
    if (e >= 128) return;
    int M = bucket_cnt[e];
    int n0 = blockIdx.y * 32;
    if (n0 >= M) return;
    int m_cnt = M - n0;
    if (m_cnt > 32) m_cnt = 32;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = wid >> 1;
    int wn = wid & 1;
    int row0 = blockIdx.x * 64;
    int off0 = bucket_off[e] + n0;

    __shared__ int s_ts[32];
    __shared__ float s_sc[32];
    __shared__ int s_ki[32];
    if (threadIdx.x < m_cnt) {
        int t = bucket_t[off0 + threadIdx.x];
        s_ts[threadIdx.x] = t;
        s_sc[threadIdx.x] = x_sc[t];
        s_ki[threadIdx.x] = bucket_ki[off0 + threadIdx.x];
    }
    __syncthreads();

    __shared__ unsigned int sAg[64][20]; // 64 rows x 16 int32 (+4 pad)
    __shared__ unsigned int sAu[64][20];
    __shared__ unsigned int sB[32][20];  // 32 tokens x 16 int32 (+4 pad)

    const int* __restrict__ wg_base = w_i8_batch + ((unsigned long long)blockIdx.z * N2_HIDDEN + row0) * 576;
    const int* __restrict__ wu_base = w_i8_batch + ((unsigned long long)blockIdx.z * N2_HIDDEN + N2_INTER_DIM + row0) * 576;

    int acc_g[2][2][4] = {};
    int acc_u[2][2][4] = {};
    int gid = lane >> 2;
    int tid = lane & 3;

    for (int k0 = 0; k0 < 576; k0 += 16) {
        // Load sAg & sAu: 64 rows x 16 int32 = 1024 int32s (8 per thread)
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 128 + threadIdx.x;
            int rm = idx >> 4;
            int rk = idx & 15;
            sAg[rm][rk] = (unsigned int)wg_base[(unsigned long long)rm * 576 + k0 + rk];
            sAu[rm][rk] = (unsigned int)wu_base[(unsigned long long)rm * 576 + k0 + rk];
        }
        // Load sB: 32 tokens x 16 int32 = 512 int32s (4 per thread)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = s * 128 + threadIdx.x;
            int rn = idx >> 4;
            int rk = idx & 15;
            sB[rn][rk] = (rn < m_cnt) ? (unsigned int)x_q8[(unsigned long long)s_ts[rn] * 576 + k0 + rk] : 0u;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k8 = kk * 8;
            unsigned int ag[2][4], au[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm * 32 + mi * 16 + gid;
                ag[mi][0] = sAg[r0][k8 + tid];     ag[mi][1] = sAg[r0 + 8][k8 + tid];
                ag[mi][2] = sAg[r0][k8 + tid + 4]; ag[mi][3] = sAg[r0 + 8][k8 + tid + 4];
                au[mi][0] = sAu[r0][k8 + tid];     au[mi][1] = sAu[r0 + 8][k8 + tid];
                au[mi][2] = sAu[r0][k8 + tid + 4]; au[mi][3] = sAu[r0 + 8][k8 + tid + 4];
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c0 = wn * 16 + ni * 8 + gid;
                unsigned int b0 = sB[c0][k8 + tid];
                unsigned int b1 = sB[c0][k8 + tid + 4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k32_s8(acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3],
                                    ag[mi][0], ag[mi][1], ag[mi][2], ag[mi][3], b0, b1);
                    mma_m16n8k32_s8(acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3],
                                    au[mi][0], au[mi][1], au[mi][2], au[mi][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = row0 + wm * 32 + mi * 16 + gid;
        int r1 = r0 + 8;
        float ag0 = fp16_to_f32(exp_a[r0]) * 0.027777777777777776f;
        float au0 = fp16_to_f32(exp_a[r0 + N2_INTER_DIM]) * 0.027777777777777776f;
        float ag1 = fp16_to_f32(exp_a[r1]) * 0.027777777777777776f;
        float au1 = fp16_to_f32(exp_a[r1 + N2_INTER_DIM]) * 0.027777777777777776f;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = wn * 16 + ni * 8 + tid * 2;
            int c1 = c0 + 1;
            if (c0 < m_cnt) {
                float sc0 = s_sc[c0];
                int slot0 = s_ts[c0] * 8 + s_ki[c0];
                float gr0 = (float)acc_g[mi][ni][0] * (ag0 * sc0);
                float ur0 = (float)acc_u[mi][ni][0] * (au0 * sc0);
                hmid[slot0 * N2_INTER_DIM + r0] = (tanhf(gr0 * 0.25f) * 4.0f * sigmoid_f(gr0)) * (tanhf(ur0 * 0.04f) * 25.0f);
                float gr1 = (float)acc_g[mi][ni][2] * (ag1 * sc0);
                float ur1 = (float)acc_u[mi][ni][2] * (au1 * sc0);
                hmid[slot0 * N2_INTER_DIM + r1] = (tanhf(gr1 * 0.25f) * 4.0f * sigmoid_f(gr1)) * (tanhf(ur1 * 0.04f) * 25.0f);
            }
            if (c1 < m_cnt) {
                float sc1 = s_sc[c1];
                int slot1 = s_ts[c1] * 8 + s_ki[c1];
                float gr0 = (float)acc_g[mi][ni][1] * (ag0 * sc1);
                float ur0 = (float)acc_u[mi][ni][1] * (au0 * sc1);
                hmid[slot1 * N2_INTER_DIM + r0] = (tanhf(gr0 * 0.25f) * 4.0f * sigmoid_f(gr0)) * (tanhf(ur0 * 0.04f) * 25.0f);
                float gr1 = (float)acc_g[mi][ni][3] * (ag1 * sc1);
                float ur1 = (float)acc_u[mi][ni][3] * (au1 * sc1);
                hmid[slot1 * N2_INTER_DIM + r1] = (tanhf(gr1 * 0.25f) * 4.0f * sigmoid_f(gr1)) * (tanhf(ur1 * 0.04f) * 25.0f);
            }
        }
    }
#endif
}

extern "C" __global__ void k_moe_dn_mma(
    const int* __restrict__ w_i8_batch, const unsigned short* __restrict__ alpha,
    const int* __restrict__ h_q8, const float* __restrict__ h_sc,
    const int* __restrict__ bucket_cnt, const int* __restrict__ bucket_off,
    const int* __restrict__ bucket_t, const int* __restrict__ bucket_ki,
    int e_base, float* __restrict__ exp_outs
) {
#if __CUDA_ARCH__ >= 750
    // grid: (36, max_n_tiles, 16), block: 128 (4 warps: 2x2 of 32x16 -> 64 rows x 32 tokens)
    int e = e_base + blockIdx.z;
    if (e >= 128) return;
    int M = bucket_cnt[e];
    int n0 = blockIdx.y * 32;
    if (n0 >= M) return;
    int m_cnt = M - n0;
    if (m_cnt > 32) m_cnt = 32;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = wid >> 1;
    int wn = wid & 1;
    int row0 = blockIdx.x * 64;
    int off0 = bucket_off[e] + n0;

    __shared__ int s_slots[32];
    __shared__ float s_sc[32];
    if (threadIdx.x < m_cnt) {
        int slot = bucket_t[off0 + threadIdx.x] * N2_TOP_K + bucket_ki[off0 + threadIdx.x];
        s_slots[threadIdx.x] = slot;
        s_sc[threadIdx.x] = h_sc[slot];
    }
    __syncthreads();

    __shared__ unsigned int sAd[64][20];
    __shared__ unsigned int sB[32][20];

    const int* __restrict__ wd_base = w_i8_batch + ((unsigned long long)blockIdx.z * N2_HIDDEN + row0) * 288;
    int acc[2][2][4] = {};
    int gid = lane >> 2;
    int tid = lane & 3;

    for (int k0 = 0; k0 < 288; k0 += 16) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = s * 128 + threadIdx.x;
            int rm = idx >> 4;
            int rk = idx & 15;
            sAd[rm][rk] = (unsigned int)wd_base[(unsigned long long)rm * 288 + k0 + rk];
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = s * 128 + threadIdx.x;
            int rn = idx >> 4;
            int rk = idx & 15;
            sB[rn][rk] = (rn < m_cnt) ? (unsigned int)h_q8[(unsigned long long)s_slots[rn] * 288 + k0 + rk] : 0u;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k8 = kk * 8;
            unsigned int ad[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm * 32 + mi * 16 + gid;
                ad[mi][0] = sAd[r0][k8 + tid];     ad[mi][1] = sAd[r0 + 8][k8 + tid];
                ad[mi][2] = sAd[r0][k8 + tid + 4]; ad[mi][3] = sAd[r0 + 8][k8 + tid + 4];
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c0 = wn * 16 + ni * 8 + gid;
                unsigned int b0 = sB[c0][k8 + tid];
                unsigned int b1 = sB[c0][k8 + tid + 4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k32_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                    ad[mi][0], ad[mi][1], ad[mi][2], ad[mi][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = row0 + wm * 32 + mi * 16 + gid;
        int r1 = r0 + 8;
        float ad0 = fp16_to_f32(exp_a[r0]) * 0.027777777777777776f;
        float ad1 = fp16_to_f32(exp_a[r1]) * 0.027777777777777776f;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = wn * 16 + ni * 8 + tid * 2;
            int c1 = c0 + 1;
            if (c0 < m_cnt) {
                float sc0 = s_sc[c0];
                int slot0 = s_slots[c0];
                exp_outs[slot0 * N2_HIDDEN + r0] = (float)acc[mi][ni][0] * (ad0 * sc0);
                exp_outs[slot0 * N2_HIDDEN + r1] = (float)acc[mi][ni][2] * (ad1 * sc0);
            }
            if (c1 < m_cnt) {
                float sc1 = s_sc[c1];
                int slot1 = s_slots[c1];
                exp_outs[slot1 * N2_HIDDEN + r0] = (float)acc[mi][ni][1] * (ad0 * sc1);
                exp_outs[slot1 * N2_HIDDEN + r1] = (float)acc[mi][ni][3] * (ad1 * sc1);
            }
        }
    }
#endif
}

extern "C" __global__ void k_moe_gu_grouped(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned short* __restrict__ alpha, const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ x_q8, const float* __restrict__ x_sc,
    const int* __restrict__ active_exps,
    const int* __restrict__ bucket_cnt, const int* __restrict__ bucket_off,
    const int* __restrict__ bucket_t, const int* __restrict__ bucket_ki,
    float* __restrict__ hmid
) {
    int e = active_exps[blockIdx.y];
    if (e < 0) return;
    int M = bucket_cnt[e];
    if (M == 0) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid; // 0..1151 (8 warps/block)

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    for (int i = threadIdx.x; i < N2_HYB_LUT_U32; i += blockDim.x) s_lut[i] = exp_lut_u32[i];
    __syncthreads();
    if (row >= N2_INTER_DIM) return;

    int r = (int)rates[e];
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * 4ull;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * 2304ull * row_bytes;
    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;
    const unsigned char* __restrict__ rp_g = exp_p + (unsigned long long)row * row_bytes;
    const unsigned char* __restrict__ rp_u = exp_p + (unsigned long long)(row + N2_INTER_DIM) * row_bytes;
    float ag = fp16_to_f32(exp_a[row]) * 0.027777777777777776f;
    float au = fp16_to_f32(exp_a[row + N2_INTER_DIM]) * 0.027777777777777776f;
    int off0 = bucket_off[e];

    __shared__ int sx_q8[16][576];
    __shared__ float sx_sc[16];

    for (int m0 = 0; m0 < M; m0 += 16) {
        int mc = M - m0; if (mc > 16) mc = 16;
        int ts[16];
        for (int k = 0; k < mc; ++k) ts[k] = bucket_t[off0 + m0 + k];

        for (int k = 0; k < mc; ++k) {
            if (threadIdx.x == 0) sx_sc[k] = x_sc[ts[k]];
            const int* src = x_q8 + ts[k] * 576;
            for (int c = threadIdx.x; c < 576; c += blockDim.x) sx_q8[k][c] = src[c];
        }
        __syncthreads();

        int g_acc[16] = {}, u_acc[16] = {};
        for (int ti = 0; ti < 4; ++ti) {
            unsigned int wg0, wg1, wu0, wu1;
            trellis_load_warp(rp_g + ti * tile_bytes, nbytes, lane, wg0, wg1);
            trellis_load_warp(rp_u + ti * tile_bytes, nbytes, lane, wu0, wu1);
            int base_c = ti * 144;
            for (int st = lane; st < 160; st += 32) {
                int st_clamped = (st < 144) ? st : 0;
                unsigned short sg = trellis_state_warp(wg0, wg1, r, total_bits, st_clamped);
                unsigned short su = trellis_state_warp(wu0, wu1, r, total_bits, st_clamped);
                if (st < 144) {
                    int wg = decode_hyb_i8(s_lut, sg);
                    int wu = decode_hyb_i8(s_lut, su);
                    int c = base_c + st;
                    for (int k = 0; k < mc; ++k) {
                        int xk = sx_q8[k][c];
                        g_acc[k] = dp4a_s32(wg, xk, g_acc[k]);
                        u_acc[k] = dp4a_s32(wu, xk, u_acc[k]);
                    }
                }
            }
        }
        int gs[16], us[16];
        for (int k = 0; k < mc; ++k) {
            gs[k] = warp_sum_i32(g_acc[k]);
            us[k] = warp_sum_i32(u_acc[k]);
        }
        if (lane == 0) {
            for (int k = 0; k < mc; ++k) {
                float gr = (float)gs[k] * (ag * sx_sc[k]);
                float ur = (float)us[k] * (au * sx_sc[k]);
                float gc = tanhf(gr * 0.25f) * 4.0f;
                float uc = tanhf(ur * 0.04f) * 25.0f;
                int slot = ts[k] * N2_TOP_K + bucket_ki[off0 + m0 + k];
                hmid[slot * N2_INTER_DIM + row] = (gc * sigmoid_f(gr)) * uc;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void k_moe_dn_grouped(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned short* __restrict__ alpha, const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ h_q8, const float* __restrict__ h_sc,
    const int* __restrict__ active_exps,
    const int* __restrict__ bucket_cnt, const int* __restrict__ bucket_off,
    const int* __restrict__ bucket_t, const int* __restrict__ bucket_ki,
    float* __restrict__ exp_outs
) {
    int e = active_exps[blockIdx.y];
    if (e < 0) return;
    int M = bucket_cnt[e];
    if (M == 0) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid; // 0..2303

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    for (int i = threadIdx.x; i < N2_HYB_LUT_U32; i += blockDim.x) s_lut[i] = exp_lut_u32[i];
    __syncthreads();
    if (row >= N2_HIDDEN) return;

    int r = (int)rates[e];
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * 2ull;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * 2304ull * row_bytes;
    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;
    const unsigned char* __restrict__ rp_d = exp_p + (unsigned long long)row * row_bytes;
    float ad = fp16_to_f32(exp_a[row]) * 0.027777777777777776f;
    int off0 = bucket_off[e];

    __shared__ int sh_q8[16][288];
    __shared__ float sh_sc[16];

    for (int m0 = 0; m0 < M; m0 += 16) {
        int mc = M - m0; if (mc > 16) mc = 16;
        int slots[16];
        for (int k = 0; k < mc; ++k) slots[k] = bucket_t[off0 + m0 + k] * N2_TOP_K + bucket_ki[off0 + m0 + k];

        for (int k = 0; k < mc; ++k) {
            if (threadIdx.x == 0) sh_sc[k] = h_sc[slots[k]];
            const int* src = h_q8 + slots[k] * 288;
            for (int c = threadIdx.x; c < 288; c += blockDim.x) sh_q8[k][c] = src[c];
        }
        __syncthreads();

        int d_acc[16] = {};
        for (int ti = 0; ti < 2; ++ti) {
            unsigned int wd0, wd1;
            trellis_load_warp(rp_d + ti * tile_bytes, nbytes, lane, wd0, wd1);
            int base_c = ti * 144;
            for (int st = lane; st < 160; st += 32) {
                int st_clamped = (st < 144) ? st : 0;
                unsigned short sd = trellis_state_warp(wd0, wd1, r, total_bits, st_clamped);
                if (st < 144) {
                    int wd = decode_hyb_i8(s_lut, sd);
                    int c = base_c + st;
                    for (int k = 0; k < mc; ++k) d_acc[k] = dp4a_s32(wd, sh_q8[k][c], d_acc[k]);
                }
            }
        }
        int ds[16];
        for (int k = 0; k < mc; ++k) ds[k] = warp_sum_i32(d_acc[k]);
        if (lane == 0) {
            for (int k = 0; k < mc; ++k) exp_outs[slots[k] * N2_HIDDEN + row] = (float)ds[k] * (ad * sh_sc[k]);
        }
        __syncthreads();
    }
}

template<bool FAST_R>
__device__ __forceinline__ void moe_gu_tile_m32_impl(
    const unsigned char* __restrict__ rp_g, const unsigned char* __restrict__ rp_u,
    int r, int nbytes, int total_bits, unsigned long long tile_bytes,
    const unsigned int* __restrict__ s_lut,
    int (*sx_q8)[32][144], const int* __restrict__ s_ts,
    const int* __restrict__ x_q8,
    int tid, int lane, int row, int mc,
    int (&g_acc)[32], int (&u_acc)[32]
) {
    const int total4 = mc * 36;
    // Preload ti=0 into buffer 0
    for (int idx = tid; idx < total4; idx += 256) {
        int k = (idx * 1821) >> 16;
        int c4 = (idx - k * 36) << 2;
        *reinterpret_cast<int4*>(&sx_q8[0][k][c4]) =
            *reinterpret_cast<const int4*>(x_q8 + (unsigned long long)s_ts[k] * 576ull + c4);
    }
    __syncthreads();

    for (int ti = 0; ti < 4; ++ti) {
        int buf = ti & 1;
        int nxt = buf ^ 1;
        unsigned int wg0 = 0u, wg1 = 0u, wu0 = 0u, wu1 = 0u;
        if (row < N2_INTER_DIM) {
            trellis_load_warp_fast(rp_g + ti * tile_bytes, nbytes, lane, wg0, wg1);
            trellis_load_warp_fast(rp_u + ti * tile_bytes, nbytes, lane, wu0, wu1);
        }
        // Populate next buffer while computing current buffer (1 sync per tile!)
        if (ti + 1 < 4) {
            int nxt_c = (ti + 1) * 144;
            for (int idx = tid; idx < total4; idx += 256) {
                int k = (idx * 1821) >> 16;
                int c4 = (idx - k * 36) << 2;
                *reinterpret_cast<int4*>(&sx_q8[nxt][k][c4]) =
                    *reinterpret_cast<const int4*>(x_q8 + (unsigned long long)s_ts[k] * 576ull + nxt_c + c4);
            }
        }

        if (row < N2_INTER_DIM) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int st = it * 32 + lane;
                unsigned short sg = FAST_R
                    ? trellis_state_warp_r124(wg0, r, total_bits, st)
                    : trellis_state_warp(wg0, wg1, r, total_bits, st);
                unsigned short su = FAST_R
                    ? trellis_state_warp_r124(wu0, r, total_bits, st)
                    : trellis_state_warp(wu0, wu1, r, total_bits, st);
                int wg = decode_hyb_i8_fast(s_lut, sg);
                int wu = decode_hyb_i8_fast(s_lut, su);
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    if (k >= mc) break;
                    int xk = sx_q8[buf][k][st];
                    g_acc[k] = dp4a_s32(wg, xk, g_acc[k]);
                    u_acc[k] = dp4a_s32(wu, xk, u_acc[k]);
                }
            }
            // Merge 16 remaining gate states (lanes 0..15) and 16 remaining up states (lanes 16..31)
            int st_c = 128 + (lane & 15);
            unsigned short sg = FAST_R
                ? trellis_state_warp_r124(wg0, r, total_bits, st_c)
                : trellis_state_warp(wg0, wg1, r, total_bits, st_c);
            unsigned short su = FAST_R
                ? trellis_state_warp_r124(wu0, r, total_bits, st_c)
                : trellis_state_warp(wu0, wu1, r, total_bits, st_c);
            unsigned short s_gu = (lane < 16) ? sg : su;
            int w_gu = decode_hyb_i8_fast(s_lut, s_gu);
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                if (k >= mc) break;
                int xk = sx_q8[buf][k][st_c];
                int prev = (lane < 16) ? g_acc[k] : u_acc[k];
                int nx = dp4a_s32(w_gu, xk, prev);
                if (lane < 16) g_acc[k] = nx; else u_acc[k] = nx;
            }
        }
        if (ti + 1 < 4) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_moe_gu_grouped_sm61(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned short* __restrict__ alpha, const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ x_q8, const float* __restrict__ x_sc,
    const int* __restrict__ active_exps,
    const int* __restrict__ bucket_cnt, const int* __restrict__ bucket_off,
    const int* __restrict__ bucket_t, const int* __restrict__ bucket_ki,
    float* __restrict__ hmid
) {
    // sm_61 MoE gate+up v3: 256 threads (8 warps/block, grid.x = 1152/8 = 144 -> 2x fewer CTAs/L2 reads),
    // BN=32 tokens/pass, double-buffered BK=144 (~41.3 KB SMEM -> 2 blocks/SM = 512 thr/SM, 1 sync/tile),
    // specialized FAST_R (2-shfl for r<=6), 4B-aligned trellis loads, merged tail iteration.
    int e = active_exps[blockIdx.y];
    if (e < 0) return;
    int M = bucket_cnt[e];
    if (M == 0) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + wid; // 0..1151

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    __shared__ int sx_q8[2][32][144];
    __shared__ int s_ts[32];
    __shared__ int s_ki[32];
    __shared__ float s_sc[32];

    for (int i = tid; i < N2_HYB_LUT_U32; i += 256) s_lut[i] = exp_lut_u32[i];

    const int r = (int)rates[e];
    const int nbytes = 18 * r;
    const int total_bits = nbytes * 8;
    const unsigned long long tile_bytes = (unsigned long long)nbytes;
    const unsigned long long row_bytes = tile_bytes * 4ull;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * 2304ull * row_bytes;
    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;
    const unsigned char* __restrict__ rp_g = exp_p + (unsigned long long)row * row_bytes;
    const unsigned char* __restrict__ rp_u = exp_p + (unsigned long long)(row + N2_INTER_DIM) * row_bytes;
    const float ag = (row < N2_INTER_DIM) ? (fp16_to_f32(exp_a[row]) * 0.027777777777777776f) : 0.0f;
    const float au = (row < N2_INTER_DIM) ? (fp16_to_f32(exp_a[row + N2_INTER_DIM]) * 0.027777777777777776f) : 0.0f;
    const int off0 = bucket_off[e];

    for (int m0 = 0; m0 < M; m0 += 32) {
        int mc = M - m0;
        if (mc > 32) mc = 32;
        if (tid < mc) {
            int t = bucket_t[off0 + m0 + tid];
            s_ts[tid] = t;
            s_ki[tid] = bucket_ki[off0 + m0 + tid];
            s_sc[tid] = x_sc[t];
        }
        __syncthreads();

        int g_acc[32], u_acc[32];
        #pragma unroll
        for (int k = 0; k < 32; ++k) { g_acc[k] = 0; u_acc[k] = 0; }

        if (nbytes <= 124) {
            moe_gu_tile_m32_impl<true>(rp_g, rp_u, r, nbytes, total_bits, tile_bytes, s_lut, sx_q8, s_ts, x_q8, tid, lane, row, mc, g_acc, u_acc);
        } else {
            moe_gu_tile_m32_impl<false>(rp_g, rp_u, r, nbytes, total_bits, tile_bytes, s_lut, sx_q8, s_ts, x_q8, tid, lane, row, mc, g_acc, u_acc);
        }

        if (row < N2_INTER_DIM) {
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                if (k >= mc) break;
                int gs = warp_sum_i32(g_acc[k]);
                int us = warp_sum_i32(u_acc[k]);
                if (lane == 0) {
                    float sc = s_sc[k];
                    float gr = (float)gs * (ag * sc);
                    float ur = (float)us * (au * sc);
                    float gc = tanhf(gr * 0.25f) * 4.0f;
                    float uc = tanhf(ur * 0.04f) * 25.0f;
                    int slot = s_ts[k] * 8 + s_ki[k];
                    hmid[(unsigned long long)slot * 1152ull + row] = (gc * sigmoid_f(gr)) * uc;
                }
            }
        }
        __syncthreads();
    }
}

template<bool FAST_R>
__device__ __forceinline__ void moe_dn_tile_m32_impl(
    const unsigned char* __restrict__ rp_d,
    int r, int nbytes, int total_bits, unsigned long long tile_bytes,
    const unsigned int* __restrict__ s_lut,
    int (*sh_q8)[144], const int* __restrict__ s_slots,
    const int* __restrict__ h_q8,
    int tid, int lane, int row, int mc,
    int (&d_acc)[32]
) {
    const int total4 = mc * 36;
    for (int ti = 0; ti < 2; ++ti) {
        const int tile_c = ti * 144;
        for (int idx = tid; idx < total4; idx += 256) {
            int k = (idx * 1821) >> 16;
            int c4 = (idx - k * 36) << 2;
            *reinterpret_cast<int4*>(&sh_q8[k][c4]) =
                *reinterpret_cast<const int4*>(h_q8 + (unsigned long long)s_slots[k] * 288ull + tile_c + c4);
        }
        unsigned int wd0 = 0u, wd1 = 0u;
        if (row < N2_HIDDEN) {
            trellis_load_warp_fast(rp_d + ti * tile_bytes, nbytes, lane, wd0, wd1);
        }
        __syncthreads();

        if (row < N2_HIDDEN) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int st = it * 32 + lane;
                unsigned short sd = FAST_R
                    ? trellis_state_warp_r124(wd0, r, total_bits, st)
                    : trellis_state_warp(wd0, wd1, r, total_bits, st);
                int wd = decode_hyb_i8_fast(s_lut, sd);
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    if (k >= mc) break;
                    d_acc[k] = dp4a_s32(wd, sh_q8[k][st], d_acc[k]);
                }
            }
            int st_c = (lane < 16) ? (128 + lane) : 0;
            unsigned short sd = FAST_R
                ? trellis_state_warp_r124(wd0, r, total_bits, st_c)
                : trellis_state_warp(wd0, wd1, r, total_bits, st_c);
            if (lane < 16) {
                int wd = decode_hyb_i8_fast(s_lut, sd);
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    if (k >= mc) break;
                    d_acc[k] = dp4a_s32(wd, sh_q8[k][st_c], d_acc[k]);
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) k_moe_dn_grouped_sm61(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned short* __restrict__ alpha, const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ h_q8, const float* __restrict__ h_sc,
    const int* __restrict__ active_exps,
    const int* __restrict__ bucket_cnt, const int* __restrict__ bucket_off,
    const int* __restrict__ bucket_t, const int* __restrict__ bucket_ki,
    float* __restrict__ exp_outs
) {
    // sm_61 MoE down v2: 256 threads (8 warps/block, grid.x = 2304/8 = 288),
    // BN=32 tokens/pass, BK=144 full trellis tile (~22.8 KB SMEM), launch_bounds(256,3) -> 3 blocks/SM (768 thr/SM).
    int e = active_exps[blockIdx.y];
    if (e < 0) return;
    int M = bucket_cnt[e];
    if (M == 0) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + wid; // 0..2303

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    __shared__ int sh_q8[32][144];
    __shared__ int s_slots[32];
    __shared__ float s_sc[32];

    for (int i = tid; i < N2_HYB_LUT_U32; i += 256) s_lut[i] = exp_lut_u32[i];

    const int r = (int)rates[e];
    const int nbytes = 18 * r;
    const int total_bits = nbytes * 8;
    const unsigned long long tile_bytes = (unsigned long long)nbytes;
    const unsigned long long row_bytes = tile_bytes * 2ull;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * 2304ull * row_bytes;
    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;
    const unsigned char* __restrict__ rp_d = exp_p + (unsigned long long)row * row_bytes;
    const float ad = (row < N2_HIDDEN) ? (fp16_to_f32(exp_a[row]) * 0.027777777777777776f) : 0.0f;
    const int off0 = bucket_off[e];

    for (int m0 = 0; m0 < M; m0 += 32) {
        int mc = M - m0;
        if (mc > 32) mc = 32;
        if (tid < mc) {
            int slot = bucket_t[off0 + m0 + tid] * N2_TOP_K + bucket_ki[off0 + m0 + tid];
            s_slots[tid] = slot;
            s_sc[tid] = h_sc[slot];
        }
        __syncthreads();

        int d_acc[32];
        #pragma unroll
        for (int k = 0; k < 32; ++k) d_acc[k] = 0;

        if (nbytes <= 124) {
            moe_dn_tile_m32_impl<true>(rp_d, r, nbytes, total_bits, tile_bytes, s_lut, sh_q8, s_slots, h_q8, tid, lane, row, mc, d_acc);
        } else {
            moe_dn_tile_m32_impl<false>(rp_d, r, nbytes, total_bits, tile_bytes, s_lut, sh_q8, s_slots, h_q8, tid, lane, row, mc, d_acc);
        }

        if (row < N2_HIDDEN) {
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                if (k >= mc) break;
                int ds = warp_sum_i32(d_acc[k]);
                if (lane == 0) {
                    exp_outs[(unsigned long long)s_slots[k] * 2304ull + row] = (float)ds * (ad * s_sc[k]);
                }
            }
        }
        __syncthreads();
    }
}

template<bool FAST_R>
__device__ __forceinline__ void moe_gu_b1_4rows_impl(
    const unsigned char* __restrict__ exp_p,
    int row_base, int r, int nbytes, int total_bits,
    unsigned long long tile_bytes, unsigned long long row_bytes,
    const unsigned int* __restrict__ s_lut,
    const int* __restrict__ sx_q8,
    int lane,
    int (&g_acc)[4], int (&u_acc)[4]
) {
    int st_c = 128 + (lane & 15);
    #pragma unroll 1
    for (int ti = 0; ti < 4; ++ti) {
        int base_c = ti * 144;
        int x0 = sx_q8[base_c + lane];
        int x1 = sx_q8[base_c + 32 + lane];
        int x2 = sx_q8[base_c + 64 + lane];
        int x3 = sx_q8[base_c + 96 + lane];
        int xc = sx_q8[base_c + st_c];
        unsigned long long t_off = (unsigned long long)ti * tile_bytes;

        #pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
            int row = row_base + rb;
            const unsigned char* __restrict__ rp_g = exp_p + (unsigned long long)row * row_bytes + t_off;
            const unsigned char* __restrict__ rp_u = exp_p + (unsigned long long)(row + N2_INTER_DIM) * row_bytes + t_off;
            unsigned int wg0, wg1, wu0, wu1;
            trellis_load_warp_fast(rp_g, nbytes, lane, wg0, wg1);
            trellis_load_warp_fast(rp_u, nbytes, lane, wu0, wu1);

            int ga = g_acc[rb], ua = u_acc[rb];
            unsigned short sg, su;
            sg = FAST_R ? trellis_state_warp_r124(wg0, r, total_bits, lane) : trellis_state_warp(wg0, wg1, r, total_bits, lane);
            su = FAST_R ? trellis_state_warp_r124(wu0, r, total_bits, lane) : trellis_state_warp(wu0, wu1, r, total_bits, lane);
            ga = dp4a_s32(decode_hyb_i8_fast(s_lut, sg), x0, ga);
            ua = dp4a_s32(decode_hyb_i8_fast(s_lut, su), x0, ua);

            sg = FAST_R ? trellis_state_warp_r124(wg0, r, total_bits, 32 + lane) : trellis_state_warp(wg0, wg1, r, total_bits, 32 + lane);
            su = FAST_R ? trellis_state_warp_r124(wu0, r, total_bits, 32 + lane) : trellis_state_warp(wu0, wu1, r, total_bits, 32 + lane);
            ga = dp4a_s32(decode_hyb_i8_fast(s_lut, sg), x1, ga);
            ua = dp4a_s32(decode_hyb_i8_fast(s_lut, su), x1, ua);

            sg = FAST_R ? trellis_state_warp_r124(wg0, r, total_bits, 64 + lane) : trellis_state_warp(wg0, wg1, r, total_bits, 64 + lane);
            su = FAST_R ? trellis_state_warp_r124(wu0, r, total_bits, 64 + lane) : trellis_state_warp(wu0, wu1, r, total_bits, 64 + lane);
            ga = dp4a_s32(decode_hyb_i8_fast(s_lut, sg), x2, ga);
            ua = dp4a_s32(decode_hyb_i8_fast(s_lut, su), x2, ua);

            sg = FAST_R ? trellis_state_warp_r124(wg0, r, total_bits, 96 + lane) : trellis_state_warp(wg0, wg1, r, total_bits, 96 + lane);
            su = FAST_R ? trellis_state_warp_r124(wu0, r, total_bits, 96 + lane) : trellis_state_warp(wu0, wu1, r, total_bits, 96 + lane);
            ga = dp4a_s32(decode_hyb_i8_fast(s_lut, sg), x3, ga);
            ua = dp4a_s32(decode_hyb_i8_fast(s_lut, su), x3, ua);

            sg = FAST_R ? trellis_state_warp_r124(wg0, r, total_bits, st_c) : trellis_state_warp(wg0, wg1, r, total_bits, st_c);
            su = FAST_R ? trellis_state_warp_r124(wu0, r, total_bits, st_c) : trellis_state_warp(wu0, wu1, r, total_bits, st_c);
            int w_gu = decode_hyb_i8_fast(s_lut, (lane < 16) ? sg : su);
            int nx = dp4a_s32(w_gu, xc, (lane < 16) ? ga : ua);
            if (lane < 16) ga = nx; else ua = nx;
            g_acc[rb] = ga;
            u_acc[rb] = ua;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) k_moe_gu_b1(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned short* __restrict__ alpha, const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ x_q8, const float* __restrict__ x_sc,
    const int* __restrict__ exp_ids, float* __restrict__ hmid
) {
    // grid: (N2_INTER_DIM / 32, N2_TOP_K, 1), block: 256 (8 warps x 4 rows/warp = 32 rows/block)
    int ki = blockIdx.y;
    int e = exp_ids[ki];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row_base = blockIdx.x * 32 + wid * 4;

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    __shared__ int sx_q8[576];
    reinterpret_cast<uint4*>(s_lut)[tid] = reinterpret_cast<const uint4*>(exp_lut_u32)[tid];
    if (tid < 144) reinterpret_cast<int4*>(sx_q8)[tid] = reinterpret_cast<const int4*>(x_q8)[tid];
    __syncthreads();
    if (row_base >= N2_INTER_DIM) return;

    int r = (int)rates[e];
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * 4ull;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * 2304ull * row_bytes;
    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;
    float xsc = x_sc[0] * 0.027777777777777776f;

    int g_acc[4] = {0, 0, 0, 0};
    int u_acc[4] = {0, 0, 0, 0};
    if (nbytes <= 124) {
        moe_gu_b1_4rows_impl<true>(exp_p, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sx_q8, lane, g_acc, u_acc);
    } else {
        moe_gu_b1_4rows_impl<false>(exp_p, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sx_q8, lane, g_acc, u_acc);
    }

    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
        int gs = warp_sum_i32(g_acc[rb]);
        int us = warp_sum_i32(u_acc[rb]);
        if (lane == 0) {
            int row = row_base + rb;
            float gr = (float)gs * (fp16_to_f32(exp_a[row]) * xsc);
            float ur = (float)us * (fp16_to_f32(exp_a[row + N2_INTER_DIM]) * xsc);
            float gc = tanhf(gr * 0.25f) * 4.0f;
            float uc = tanhf(ur * 0.04f) * 25.0f;
            hmid[ki * N2_INTER_DIM + row] = (gc * sigmoid_f(gr)) * uc;
        }
    }
}

template<bool FAST_R>
__device__ __forceinline__ void moe_dn_b1_4rows_impl(
    const unsigned char* __restrict__ exp_p,
    int row_base, int r, int nbytes, int total_bits,
    unsigned long long tile_bytes, unsigned long long row_bytes,
    const unsigned int* __restrict__ s_lut,
    const int* __restrict__ sh_q8,
    int lane,
    int (&d_acc)[4]
) {
    int st_c = (lane < 16) ? (128 + lane) : 0;
    #pragma unroll 1
    for (int ti = 0; ti < 2; ++ti) {
        int base_c = ti * 144;
        int x0 = sh_q8[base_c + lane];
        int x1 = sh_q8[base_c + 32 + lane];
        int x2 = sh_q8[base_c + 64 + lane];
        int x3 = sh_q8[base_c + 96 + lane];
        int xc = (lane < 16) ? sh_q8[base_c + st_c] : 0;
        unsigned long long t_off = (unsigned long long)ti * tile_bytes;

        #pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
            int row = row_base + rb;
            const unsigned char* __restrict__ rp_d = exp_p + (unsigned long long)row * row_bytes + t_off;
            unsigned int wd0, wd1;
            trellis_load_warp_fast(rp_d, nbytes, lane, wd0, wd1);

            int da = d_acc[rb];
            unsigned short sd;
            sd = FAST_R ? trellis_state_warp_r124(wd0, r, total_bits, lane) : trellis_state_warp(wd0, wd1, r, total_bits, lane);
            da = dp4a_s32(decode_hyb_i8_fast(s_lut, sd), x0, da);
            sd = FAST_R ? trellis_state_warp_r124(wd0, r, total_bits, 32 + lane) : trellis_state_warp(wd0, wd1, r, total_bits, 32 + lane);
            da = dp4a_s32(decode_hyb_i8_fast(s_lut, sd), x1, da);
            sd = FAST_R ? trellis_state_warp_r124(wd0, r, total_bits, 64 + lane) : trellis_state_warp(wd0, wd1, r, total_bits, 64 + lane);
            da = dp4a_s32(decode_hyb_i8_fast(s_lut, sd), x2, da);
            sd = FAST_R ? trellis_state_warp_r124(wd0, r, total_bits, 96 + lane) : trellis_state_warp(wd0, wd1, r, total_bits, 96 + lane);
            da = dp4a_s32(decode_hyb_i8_fast(s_lut, sd), x3, da);
            sd = FAST_R ? trellis_state_warp_r124(wd0, r, total_bits, st_c) : trellis_state_warp(wd0, wd1, r, total_bits, st_c);
            if (lane < 16) da = dp4a_s32(decode_hyb_i8_fast(s_lut, sd), xc, da);
            d_acc[rb] = da;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) k_moe_dn_b1(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned short* __restrict__ alpha, const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ h_q8, const float* __restrict__ h_sc,
    const int* __restrict__ exp_ids, float* __restrict__ exp_outs
) {
    // grid: (N2_HIDDEN / 32, N2_TOP_K, 1), block: 256 (8 warps x 4 rows/warp = 32 rows/block)
    int ki = blockIdx.y;
    int e = exp_ids[ki];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row_base = blockIdx.x * 32 + wid * 4;

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    __shared__ int sh_q8[288];
    reinterpret_cast<uint4*>(s_lut)[tid] = reinterpret_cast<const uint4*>(exp_lut_u32)[tid];
    const int* src = h_q8 + ki * 288;
    if (tid < 72) reinterpret_cast<int4*>(sh_q8)[tid] = reinterpret_cast<const int4*>(src)[tid];
    __syncthreads();
    if (row_base >= N2_HIDDEN) return;

    int r = (int)rates[e];
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * 2ull;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * 2304ull * row_bytes;
    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;
    float hsc = h_sc[ki] * 0.027777777777777776f;

    int d_acc[4] = {0, 0, 0, 0};
    if (nbytes <= 124) {
        moe_dn_b1_4rows_impl<true>(exp_p, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sh_q8, lane, d_acc);
    } else {
        moe_dn_b1_4rows_impl<false>(exp_p, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sh_q8, lane, d_acc);
    }

    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
        int ds = warp_sum_i32(d_acc[rb]);
        if (lane == 0) {
            int row = row_base + rb;
            exp_outs[ki * N2_HIDDEN + row] = (float)ds * (fp16_to_f32(exp_a[row]) * hsc);
        }
    }
}

template<bool FAST_R>
__device__ __forceinline__ void moe_gu_smallm_4rows_impl(
    const unsigned char* __restrict__ exp_p,
    const unsigned short* __restrict__ exp_a,
    int row_base, int r, int nbytes, int total_bits,
    unsigned long long tile_bytes, unsigned long long row_bytes,
    const unsigned int* __restrict__ s_lut,
    const int (*sx_q8)[576], const int* __restrict__ s_ts,
    const int* __restrict__ s_ki, const float* __restrict__ s_sc,
    int lane, int M, float* __restrict__ hmid
) {
    int st_c = 128 + (lane & 15);
    #pragma unroll 1
    for (int rb = 0; rb < 4; ++rb) {
        int row = row_base + rb;
        int ga[5] = {0, 0, 0, 0, 0};
        int ua[5] = {0, 0, 0, 0, 0};
        #pragma unroll 1
        for (int ti = 0; ti < 4; ++ti) {
            int base_c = ti * 144;
            unsigned long long t_off = (unsigned long long)ti * tile_bytes;
            const unsigned char* __restrict__ rp_g = exp_p + (unsigned long long)row * row_bytes + t_off;
            const unsigned char* __restrict__ rp_u = exp_p + (unsigned long long)(row + N2_INTER_DIM) * row_bytes + t_off;
            unsigned int wg0, wg1, wu0, wu1;
            trellis_load_warp_fast(rp_g, nbytes, lane, wg0, wg1);
            trellis_load_warp_fast(rp_u, nbytes, lane, wu0, wu1);

            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int st = base_c + it * 32 + lane;
                unsigned short sg = FAST_R ? trellis_state_warp_r124(wg0, r, total_bits, it * 32 + lane) : trellis_state_warp(wg0, wg1, r, total_bits, it * 32 + lane);
                unsigned short su = FAST_R ? trellis_state_warp_r124(wu0, r, total_bits, it * 32 + lane) : trellis_state_warp(wu0, wu1, r, total_bits, it * 32 + lane);
                int wg = decode_hyb_i8_fast(s_lut, sg);
                int wu = decode_hyb_i8_fast(s_lut, su);
                for (int k = 0; k < M; ++k) {
                    int xk = sx_q8[k][st];
                    ga[k] = dp4a_s32(wg, xk, ga[k]);
                    ua[k] = dp4a_s32(wu, xk, ua[k]);
                }
            }
            unsigned short sg = FAST_R ? trellis_state_warp_r124(wg0, r, total_bits, st_c) : trellis_state_warp(wg0, wg1, r, total_bits, st_c);
            unsigned short su = FAST_R ? trellis_state_warp_r124(wu0, r, total_bits, st_c) : trellis_state_warp(wu0, wu1, r, total_bits, st_c);
            int w_gu = decode_hyb_i8_fast(s_lut, (lane < 16) ? sg : su);
            int st_g = base_c + st_c;
            for (int k = 0; k < M; ++k) {
                int xk = sx_q8[k][st_g];
                int nx = dp4a_s32(w_gu, xk, (lane < 16) ? ga[k] : ua[k]);
                if (lane < 16) ga[k] = nx; else ua[k] = nx;
            }
        }
        float ag = fp16_to_f32(exp_a[row]) * 0.027777777777777776f;
        float au = fp16_to_f32(exp_a[row + N2_INTER_DIM]) * 0.027777777777777776f;
        for (int k = 0; k < M; ++k) {
            int gs = warp_sum_i32(ga[k]);
            int us = warp_sum_i32(ua[k]);
            if (lane == 0) {
                float sc = s_sc[k];
                float gr = (float)gs * (ag * sc);
                float ur = (float)us * (au * sc);
                float gc = tanhf(gr * 0.25f) * 4.0f;
                float uc = tanhf(ur * 0.04f) * 25.0f;
                int slot = s_ts[k] * N2_TOP_K + s_ki[k];
                hmid[(unsigned long long)slot * N2_INTER_DIM + row] = (gc * sigmoid_f(gr)) * uc;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) k_moe_gu_smallb(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned short* __restrict__ alpha, const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ x_q8, const float* __restrict__ x_sc,
    const int* __restrict__ active_exps,
    const int* __restrict__ bucket_cnt, const int* __restrict__ bucket_off,
    const int* __restrict__ bucket_t, const int* __restrict__ bucket_ki,
    float* __restrict__ hmid
) {
    // Small-batch MoE gate+up for speculative verify (B=2..5, so 1 <= M <= 5 per active expert)
    // grid: (N2_INTER_DIM / 32, max_act, 1), block: 256 (8 warps x 4 rows/warp = 32 rows/block)
    int e = active_exps[blockIdx.y];
    if (e < 0) return;
    int M = bucket_cnt[e];
    if (M <= 0 || M > 5) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row_base = blockIdx.x * 32 + wid * 4;
    int off0 = bucket_off[e];

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    __shared__ int sx_q8[5][576];
    __shared__ int s_ts[5];
    __shared__ int s_ki[5];
    __shared__ float s_sc[5];

    reinterpret_cast<uint4*>(s_lut)[tid] = reinterpret_cast<const uint4*>(exp_lut_u32)[tid];
    if (tid < M) {
        int t = bucket_t[off0 + tid];
        s_ts[tid] = t;
        s_ki[tid] = bucket_ki[off0 + tid];
        s_sc[tid] = x_sc[t];
    }
    __syncthreads();
    int total4 = M * 144;
    for (int idx = tid; idx < total4; idx += 256) {
        int k = idx / 144;
        int c4 = idx - k * 144;
        reinterpret_cast<int4*>(sx_q8[k])[c4] = reinterpret_cast<const int4*>(x_q8 + (unsigned long long)s_ts[k] * 576ull)[c4];
    }
    __syncthreads();
    if (row_base >= N2_INTER_DIM) return;

    int r = (int)rates[e];
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * 4ull;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * 2304ull * row_bytes;
    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;

    if (M == 1) {
        int g_acc[4] = {0, 0, 0, 0};
        int u_acc[4] = {0, 0, 0, 0};
        if (nbytes <= 124) {
            moe_gu_b1_4rows_impl<true>(exp_p, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sx_q8[0], lane, g_acc, u_acc);
        } else {
            moe_gu_b1_4rows_impl<false>(exp_p, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sx_q8[0], lane, g_acc, u_acc);
        }
        float xsc = s_sc[0] * 0.027777777777777776f;
        int slot = s_ts[0] * N2_TOP_K + s_ki[0];
        #pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
            int gs = warp_sum_i32(g_acc[rb]);
            int us = warp_sum_i32(u_acc[rb]);
            if (lane == 0) {
                int row = row_base + rb;
                float gr = (float)gs * (fp16_to_f32(exp_a[row]) * xsc);
                float ur = (float)us * (fp16_to_f32(exp_a[row + N2_INTER_DIM]) * xsc);
                float gc = tanhf(gr * 0.25f) * 4.0f;
                float uc = tanhf(ur * 0.04f) * 25.0f;
                hmid[(unsigned long long)slot * N2_INTER_DIM + row] = (gc * sigmoid_f(gr)) * uc;
            }
        }
    } else if (nbytes <= 124) {
        moe_gu_smallm_4rows_impl<true>(exp_p, exp_a, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sx_q8, s_ts, s_ki, s_sc, lane, M, hmid);
    } else {
        moe_gu_smallm_4rows_impl<false>(exp_p, exp_a, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sx_q8, s_ts, s_ki, s_sc, lane, M, hmid);
    }
}

template<bool FAST_R>
__device__ __forceinline__ void moe_dn_smallm_4rows_impl(
    const unsigned char* __restrict__ exp_p,
    const unsigned short* __restrict__ exp_a,
    int row_base, int r, int nbytes, int total_bits,
    unsigned long long tile_bytes, unsigned long long row_bytes,
    const unsigned int* __restrict__ s_lut,
    const int (*sh_q8)[288], const int* __restrict__ s_slots,
    const float* __restrict__ s_sc,
    int lane, int M, float* __restrict__ exp_outs
) {
    int st_c = (lane < 16) ? (128 + lane) : 0;
    #pragma unroll 1
    for (int rb = 0; rb < 4; ++rb) {
        int row = row_base + rb;
        int da[5] = {0, 0, 0, 0, 0};
        #pragma unroll 1
        for (int ti = 0; ti < 2; ++ti) {
            int base_c = ti * 144;
            unsigned long long t_off = (unsigned long long)ti * tile_bytes;
            const unsigned char* __restrict__ rp_d = exp_p + (unsigned long long)row * row_bytes + t_off;
            unsigned int wd0, wd1;
            trellis_load_warp_fast(rp_d, nbytes, lane, wd0, wd1);

            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int st = base_c + it * 32 + lane;
                unsigned short sd = FAST_R ? trellis_state_warp_r124(wd0, r, total_bits, it * 32 + lane) : trellis_state_warp(wd0, wd1, r, total_bits, it * 32 + lane);
                int wd = decode_hyb_i8_fast(s_lut, sd);
                for (int k = 0; k < M; ++k) {
                    da[k] = dp4a_s32(wd, sh_q8[k][st], da[k]);
                }
            }
            unsigned short sd = FAST_R ? trellis_state_warp_r124(wd0, r, total_bits, st_c) : trellis_state_warp(wd0, wd1, r, total_bits, st_c);
            if (lane < 16) {
                int wd = decode_hyb_i8_fast(s_lut, sd);
                int st_g = base_c + st_c;
                for (int k = 0; k < M; ++k) {
                    da[k] = dp4a_s32(wd, sh_q8[k][st_g], da[k]);
                }
            }
        }
        float ad = fp16_to_f32(exp_a[row]) * 0.027777777777777776f;
        for (int k = 0; k < M; ++k) {
            int ds = warp_sum_i32(da[k]);
            if (lane == 0) {
                exp_outs[(unsigned long long)s_slots[k] * N2_HIDDEN + row] = (float)ds * (ad * s_sc[k]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) k_moe_dn_smallb(
    const unsigned long long* __restrict__ pr_ptrs, const signed char* __restrict__ rates, const int* __restrict__ ranks,
    const unsigned short* __restrict__ alpha, const unsigned int* __restrict__ exp_lut_u32,
    const int* __restrict__ h_q8, const float* __restrict__ h_sc,
    const int* __restrict__ active_exps,
    const int* __restrict__ bucket_cnt, const int* __restrict__ bucket_off,
    const int* __restrict__ bucket_t, const int* __restrict__ bucket_ki,
    float* __restrict__ exp_outs
) {
    // Small-batch MoE down for speculative verify (B=2..5, so 1 <= M <= 5 per active expert)
    // grid: (N2_HIDDEN / 32, max_act, 1), block: 256 (8 warps x 4 rows/warp = 32 rows/block)
    int e = active_exps[blockIdx.y];
    if (e < 0) return;
    int M = bucket_cnt[e];
    if (M <= 0 || M > 5) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row_base = blockIdx.x * 32 + wid * 4;
    int off0 = bucket_off[e];

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    __shared__ int sh_q8[5][288];
    __shared__ int s_slots[5];
    __shared__ float s_sc[5];

    reinterpret_cast<uint4*>(s_lut)[tid] = reinterpret_cast<const uint4*>(exp_lut_u32)[tid];
    if (tid < M) {
        int slot = bucket_t[off0 + tid] * N2_TOP_K + bucket_ki[off0 + tid];
        s_slots[tid] = slot;
        s_sc[tid] = h_sc[slot];
    }
    __syncthreads();
    int total4 = M * 72;
    for (int idx = tid; idx < total4; idx += 256) {
        int k = idx / 72;
        int c4 = idx - k * 72;
        reinterpret_cast<int4*>(sh_q8[k])[c4] = reinterpret_cast<const int4*>(h_q8 + (unsigned long long)s_slots[k] * 288ull)[c4];
    }
    __syncthreads();
    if (row_base >= N2_HIDDEN) return;

    int r = (int)rates[e];
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * 2ull;
    const unsigned char* __restrict__ exp_p = (const unsigned char*)pr_ptrs[r] + (unsigned long long)ranks[e] * 2304ull * row_bytes;
    const unsigned short* __restrict__ exp_a = alpha + (unsigned long long)e * 2304ull;

    if (M == 1) {
        int d_acc[4] = {0, 0, 0, 0};
        if (nbytes <= 124) {
            moe_dn_b1_4rows_impl<true>(exp_p, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sh_q8[0], lane, d_acc);
        } else {
            moe_dn_b1_4rows_impl<false>(exp_p, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sh_q8[0], lane, d_acc);
        }
        float hsc = s_sc[0] * 0.027777777777777776f;
        int slot = s_slots[0];
        #pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
            int ds = warp_sum_i32(d_acc[rb]);
            if (lane == 0) {
                int row = row_base + rb;
                exp_outs[(unsigned long long)slot * N2_HIDDEN + row] = (float)ds * (fp16_to_f32(exp_a[row]) * hsc);
            }
        }
    } else if (nbytes <= 124) {
        moe_dn_smallm_4rows_impl<true>(exp_p, exp_a, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sh_q8, s_slots, s_sc, lane, M, exp_outs);
    } else {
        moe_dn_smallm_4rows_impl<false>(exp_p, exp_a, row_base, r, nbytes, total_bits, tile_bytes, row_bytes, s_lut, sh_q8, s_slots, s_sc, lane, M, exp_outs);
    }
}

extern "C" __global__ void k_moe_scatter_sum(
    const float* exp_outs, const float* exp_w, float* y_moe
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (c >= N2_HIDDEN) return;
    float acc = 0.0f;
    for (int ki = 0; ki < N2_TOP_K; ++ki) {
        acc += exp_outs[(t * N2_TOP_K + ki) * N2_HIDDEN + c] * exp_w[t * N2_TOP_K + ki];
    }
    y_moe[t * N2_HIDDEN + c] = acc;
}

extern "C" __global__ void k_head_logits(
    const unsigned char* __restrict__ head_base, const unsigned int* __restrict__ rank_in_tier,
    unsigned long long off_q4, unsigned long long off_q3, unsigned long long off_tail, unsigned long long off_vb,
    int vb_start, int n_q4, int n_q3, int n_tail, int tail_r,
    const unsigned int* __restrict__ vocab_lut_u32, const float* __restrict__ h_rot, const float* __restrict__ h_unrot,
    float* __restrict__ logits, int vocab_size, int n_vecs
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = blockIdx.x * 8 + wid;
    int v = blockIdx.y;
    __shared__ float snf4[16][32];
    __shared__ float snf3[8][32];
    __shared__ unsigned int s_vlut[N2_HYB_LUT_U32];
    for (int i = threadIdx.x; i < 512; i += 256) snf4[i >> 5][i & 31] = NF4_C[i >> 5];
    snf3[threadIdx.x >> 5][lane] = NF3_C[threadIdx.x >> 5];
    for (int i = threadIdx.x; i < N2_HYB_LUT_U32; i += 256) s_vlut[i] = vocab_lut_u32[i];
    __syncthreads();
    if (tid >= vocab_size || v >= n_vecs) return;

    const float* hv = (tid < vb_start) ? (h_rot + v * N2_HIDDEN) : (h_unrot + v * N2_HIDDEN);
    float acc = 0.0f;
    if (tid >= vb_start) {
        int r = tid - vb_start;
        const unsigned short* bf = (const unsigned short*)(head_base + off_vb) + (unsigned long long)r * 2304ull;
        for (int c = lane; c < N2_HIDDEN; c += 32) acc += bf16_to_f32(bf[c]) * hv[c];
    } else {
        unsigned char tier = (head_base[tid >> 2] >> ((tid & 3) * 2)) & 3;
        unsigned int rk = rank_in_tier[tid];
        if (tier == 0) {
            const unsigned char* qp = head_base + off_q4 + (unsigned long long)rk * 1152ull;
            const unsigned short* sp = (const unsigned short*)(head_base + off_q4 + (unsigned long long)n_q4 * 1152ull + (unsigned long long)rk * 36ull);
            const unsigned short* q16 = (const unsigned short*)qp;
            for (int g = 0; g < 18; ++g) {
                float sc = fp16_to_f32(sp[g]);
                unsigned short word = q16[g * 32 + lane];
                float w0 = snf4[word & 15u][lane] * sc;
                float w1 = snf4[(word >> 4) & 15u][lane] * sc;
                float w2 = snf4[(word >> 8) & 15u][lane] * sc;
                float w3 = snf4[(word >> 12) & 15u][lane] * sc;
                const float4 xv = *((const float4*)(hv + g * 128 + lane * 4));
                acc += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
            }
        } else if (tier == 1) {
            const unsigned char* qp = head_base + off_q3 + (unsigned long long)rk * 864ull;
            const unsigned short* sp = (const unsigned short*)(head_base + off_q3 + (unsigned long long)n_q3 * 864ull + (unsigned long long)rk * 36ull);
            for (int i = lane; i < N2_HIDDEN; i += 32) {
                float sc = fp16_to_f32(sp[i >> 7]);
                int bo = (i * 3) >> 3;
                unsigned int wv = qp[bo] | ((unsigned int)qp[bo + 1] << 8);
                float w = snf3[(wv >> ((i * 3) & 7)) & 7u][lane] * sc;
                acc += w * hv[i];
            }
        } else {
            unsigned long long tb = (unsigned long long)(18 * tail_r);
            unsigned long long rb = 4ull * tb;
            const unsigned char* pp = head_base + off_tail + (unsigned long long)rk * rb;
            const unsigned short* ap = (const unsigned short*)(head_base + off_tail + (unsigned long long)n_tail * rb) + rk;
            float alpha = fp16_to_f32(*ap) * 0.027777777777777776f;
            for (int ti = 0; ti < 4; ++ti) {
                const unsigned char* tp = pp + ti * tb;
                for (int st = lane; st < 144; st += 32) {
                    unsigned short state = trellis_state_step(tp, tail_r, st);
                    float4 cb = decode_hyb_lut4(s_vlut, state);
                    const float4 xv = *((const float4*)(hv + ti * 576 + st * 4));
                    acc += cb.x * xv.x + cb.y * xv.y + cb.z * xv.z + cb.w * xv.w;
                }
            }
            acc *= alpha;
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[v * vocab_size + tid] = acc;
}

template<int NV>
__device__ __forceinline__ void head_logits_mv_impl(
    const unsigned char* __restrict__ head_base, const unsigned int* __restrict__ rank_in_tier,
    unsigned long long off_q4, unsigned long long off_q3, unsigned long long off_tail, unsigned long long off_vb,
    int vb_start, int n_q4, int n_q3, int n_tail, int tail_r,
    const unsigned int* __restrict__ vocab_lut_u32, const float* __restrict__ h_rot, const float* __restrict__ h_unrot,
    float* __restrict__ logits, int vocab_size
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tid = blockIdx.x * 8 + wid;
    __shared__ float snf4[16][32];
    __shared__ float snf3[8][32];
    __shared__ unsigned int s_vlut[N2_HYB_LUT_U32];
    for (int i = threadIdx.x; i < 512; i += 256) snf4[i >> 5][i & 31] = NF4_C[i >> 5];
    snf3[threadIdx.x >> 5][lane] = NF3_C[threadIdx.x >> 5];
    for (int i = threadIdx.x; i < N2_HYB_LUT_U32; i += 256) s_vlut[i] = vocab_lut_u32[i];
    __syncthreads();
    if (tid >= vocab_size) return;

    const float* hv_base = (tid < vb_start) ? h_rot : h_unrot;
    float acc[NV] = {};
    if (tid >= vb_start) {
        int r = tid - vb_start;
        const unsigned short* bf = (const unsigned short*)(head_base + off_vb) + (unsigned long long)r * 2304ull;
        for (int c = lane; c < N2_HIDDEN; c += 32) {
            float w = bf16_to_f32(bf[c]);
            #pragma unroll
            for (int v = 0; v < NV; ++v) acc[v] += w * hv_base[v * N2_HIDDEN + c];
        }
    } else {
        unsigned char tier = (head_base[tid >> 2] >> ((tid & 3) * 2)) & 3;
        unsigned int rk = rank_in_tier[tid];
        if (tier == 0) {
            const unsigned char* qp = head_base + off_q4 + (unsigned long long)rk * 1152ull;
            const unsigned short* sp = (const unsigned short*)(head_base + off_q4 + (unsigned long long)n_q4 * 1152ull + (unsigned long long)rk * 36ull);
            const unsigned short* q16 = (const unsigned short*)qp;
            for (int g = 0; g < 18; ++g) {
                float sc = fp16_to_f32(sp[g]);
                unsigned short word = q16[g * 32 + lane];
                float w0 = snf4[word & 15u][lane] * sc;
                float w1 = snf4[(word >> 4) & 15u][lane] * sc;
                float w2 = snf4[(word >> 8) & 15u][lane] * sc;
                float w3 = snf4[(word >> 12) & 15u][lane] * sc;
                int off_c = g * 128 + lane * 4;
                #pragma unroll
                for (int v = 0; v < NV; ++v) {
                    const float4 xv = *((const float4*)(hv_base + v * N2_HIDDEN + off_c));
                    acc[v] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
                }
            }
        } else if (tier == 1) {
            const unsigned char* qp = head_base + off_q3 + (unsigned long long)rk * 864ull;
            const unsigned short* sp = (const unsigned short*)(head_base + off_q3 + (unsigned long long)n_q3 * 864ull + (unsigned long long)rk * 36ull);
            for (int i = lane; i < N2_HIDDEN; i += 32) {
                float sc = fp16_to_f32(sp[i >> 7]);
                int bo = (i * 3) >> 3;
                unsigned int wv = qp[bo] | ((unsigned int)qp[bo + 1] << 8);
                float w = snf3[(wv >> ((i * 3) & 7)) & 7u][lane] * sc;
                #pragma unroll
                for (int v = 0; v < NV; ++v) acc[v] += w * hv_base[v * N2_HIDDEN + i];
            }
        } else {
            unsigned long long tb = (unsigned long long)(18 * tail_r);
            unsigned long long rb = 4ull * tb;
            const unsigned char* pp = head_base + off_tail + (unsigned long long)rk * rb;
            const unsigned short* ap = (const unsigned short*)(head_base + off_tail + (unsigned long long)n_tail * rb) + rk;
            float alpha = fp16_to_f32(*ap) * 0.027777777777777776f;
            for (int ti = 0; ti < 4; ++ti) {
                const unsigned char* tp = pp + ti * tb;
                for (int st = lane; st < 144; st += 32) {
                    unsigned short state = trellis_state_step(tp, tail_r, st);
                    float4 cb = decode_hyb_lut4(s_vlut, state);
                    int off_c = ti * 576 + st * 4;
                    #pragma unroll
                    for (int v = 0; v < NV; ++v) {
                        const float4 xv = *((const float4*)(hv_base + v * N2_HIDDEN + off_c));
                        acc[v] += cb.x * xv.x + cb.y * xv.y + cb.z * xv.z + cb.w * xv.w;
                    }
                }
            }
            #pragma unroll
            for (int v = 0; v < NV; ++v) acc[v] *= alpha;
        }
    }
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        float s = warp_sum(acc[v]);
        if (lane == 0) logits[v * vocab_size + tid] = s;
    }
}

#define DEFINE_HEAD_MV(NV) \
extern "C" __global__ void k_head_logits_mv##NV( \
    const unsigned char* __restrict__ head_base, const unsigned int* __restrict__ rank_in_tier, \
    unsigned long long off_q4, unsigned long long off_q3, unsigned long long off_tail, unsigned long long off_vb, \
    int vb_start, int n_q4, int n_q3, int n_tail, int tail_r, \
    const unsigned int* __restrict__ vocab_lut_u32, const float* __restrict__ h_rot, const float* __restrict__ h_unrot, \
    float* __restrict__ logits, int vocab_size, int n_vecs \
) { \
    (void)n_vecs; \
    head_logits_mv_impl<NV>(head_base, rank_in_tier, off_q4, off_q3, off_tail, off_vb, \
        vb_start, n_q4, n_q3, n_tail, tail_r, vocab_lut_u32, h_rot, h_unrot, logits, vocab_size); \
}
DEFINE_HEAD_MV(2)
DEFINE_HEAD_MV(3)
DEFINE_HEAD_MV(4)
DEFINE_HEAD_MV(5)
#undef DEFINE_HEAD_MV

extern "C" __global__ void k_argmax_s1(const float* logits, float* pmax, int* pid, int vocab_size) {
    int v = blockIdx.y;
    const float* lv = logits + v * vocab_size;
    float bm = -1e30f; int bi = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < vocab_size; i += gridDim.x * 256) {
        float val = lv[i];
        if (val > bm) { bm = val; bi = i; }
    }
    __shared__ float sm[256]; __shared__ int si[256];
    sm[threadIdx.x] = bm; si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && sm[threadIdx.x + s] > sm[threadIdx.x]) {
            sm[threadIdx.x] = sm[threadIdx.x + s];
            si[threadIdx.x] = si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        pmax[v * gridDim.x + blockIdx.x] = sm[0];
        pid[v * gridDim.x + blockIdx.x] = si[0];
    }
}

extern "C" __global__ void k_argmax_s2(const float* pmax, const int* pid, int* best_ids, int n_blocks) {
    int v = blockIdx.x;
    float bm = -1e30f; int bi = 0;
    if (threadIdx.x < n_blocks) {
        bm = pmax[v * n_blocks + threadIdx.x];
        bi = pid[v * n_blocks + threadIdx.x];
    }
    __shared__ float sm[256]; __shared__ int si[256];
    sm[threadIdx.x] = bm; si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && sm[threadIdx.x + s] > sm[threadIdx.x]) {
            sm[threadIdx.x] = sm[threadIdx.x + s];
            si[threadIdx.x] = si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) best_ids[v] = si[0];
}

// GPU-side sampling kernels (LOGIT_CAP=30, repeat/DRY penalties, min_p, top_p, temp, greedy prob)
struct GpuSampleCfg {
    float temp;
    float top_p;
    float min_p;
    float repeat_penalty;
    float rand_u;
    int n_pen;
    int want_prob;
    int _pad;
};

extern "C" __global__ void k_cap_logits(float* logits, int vocab_size, int* cand_cnt, float* total_sum) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *cand_cnt = 0;
        *total_sum = 0.0f;
    }
    for (int i = blockIdx.x * 256 + threadIdx.x; i < vocab_size; i += gridDim.x * 256) {
        logits[i] = 30.0f * tanhf(logits[i] * (1.0f / 30.0f));
    }
}

extern "C" __global__ void k_apply_penalties(
    float* logits, const GpuSampleCfg* cfg,
    const int* pen_ids, const float* pen_add, const unsigned char* pen_rep, int vocab_size
) {
    int n_pen = cfg->n_pen;
    float rp = cfg->repeat_penalty;
    for (int i = threadIdx.x; i < n_pen; i += 256) {
        int id = pen_ids[i];
        if (id >= 0 && id < vocab_size) {
            float v = logits[id];
            if (pen_rep[i]) v = (v > 0.0f) ? (v / rp) : (v * rp);
            v -= pen_add[i];
            logits[id] = v;
        }
    }
}

extern "C" __global__ void k_sample_collect(
    const float* logits, const int* best_id_ptr, const GpuSampleCfg* cfg, int vocab_size,
    int* cand_cnt, int* cand_ids, float* cand_w, float* total_sum
) {
    float temp = cfg->temp;
    int want_prob = cfg->want_prob;
    if (temp <= 0.0f && !want_prob) return;
    float max_l = logits[*best_id_ptr];
    float t_eff = (temp > 0.0f) ? temp : 1.0f;
    float inv_t = 1.0f / t_eff;
    float min_thresh = (cfg->min_p > 0.0f && temp > 0.0f)
        ? (max_l + t_eff * logf(cfg->min_p))
        : (max_l - 12.0f * t_eff);
    float sum_cut = max_l - 20.0f * t_eff;
    float local_sum = 0.0f;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < vocab_size; i += gridDim.x * 256) {
        float val = logits[i];
        if (val >= sum_cut) {
            float w = expf((val - max_l) * inv_t);
            local_sum += w;
            if (temp > 0.0f && val >= min_thresh) {
                int idx = atomicAdd(cand_cnt, 1);
                if (idx < 1024) {
                    cand_ids[idx] = i;
                    cand_w[idx] = w;
                }
            }
        }
    }
    float bs = block_sum_256(local_sum);
    if (threadIdx.x == 0 && bs > 0.0f) atomicAdd(total_sum, bs);
}

extern "C" __global__ void k_sample_draw(
    const GpuSampleCfg* cfg, const int* cand_cnt, const int* cand_ids, const float* cand_w,
    const float* total_sum, int* best_id_ptr, float* best_prob_ptr
) {
    if (cfg->temp <= 0.0f) {
        if (threadIdx.x == 0 && cfg->want_prob) {
            float ts = *total_sum;
            *best_prob_ptr = (ts > 0.0f) ? (1.0f / ts) : 1.0f;
        }
        return;
    }
    int n = *cand_cnt;
    if (n <= 0) {
        if (threadIdx.x == 0 && cfg->want_prob) *best_prob_ptr = 1.0f;
        return;
    }
    if (n > 1024) {
        if (threadIdx.x == 0) *best_id_ptr = -1;
        return;
    }
    int P = 2;
    while (P < n && P < 1024) P <<= 1;
    __shared__ float sw[1024];
    __shared__ int si[1024];
    for (int i = threadIdx.x; i < P; i += 256) {
        if (i < n) {
            sw[i] = cand_w[i];
            si[i] = cand_ids[i];
        } else {
            sw[i] = -1.0f;
            si[i] = 0;
        }
    }
    __syncthreads();
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < P; i += 256) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) != 0);
                    if ((asc && sw[i] > sw[ixj]) || (!asc && sw[i] < sw[ixj])) {
                        float tw = sw[i]; sw[i] = sw[ixj]; sw[ixj] = tw;
                        int ti = si[i]; si[i] = si[ixj]; si[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        double csum = 0.0;
        for (int i = 0; i < n; ++i) csum += (double)sw[i];
        int keep = n;
        if (cfg->top_p < 1.0f && csum > 0.0) {
            double cum = 0.0;
            for (int i = 0; i < n; ++i) {
                cum += (double)sw[i] / csum;
                if (cum >= (double)cfg->top_p) { keep = i + 1; break; }
            }
            if (keep < 1) keep = 1;
        }
        double ksum = 0.0;
        for (int i = 0; i < keep; ++i) ksum += (double)sw[i];
        double r = (double)cfg->rand_u * ksum;
        double acc = 0.0;
        int chosen_id = si[0];
        float chosen_w = sw[0];
        for (int i = 0; i < keep; ++i) {
            acc += (double)sw[i];
            if (acc >= r) { chosen_id = si[i]; chosen_w = sw[i]; break; }
        }
        *best_id_ptr = chosen_id;
        if (cfg->want_prob) {
            float ts = *total_sum;
            *best_prob_ptr = (ts > 0.0f) ? (chosen_w / ts) : 1.0f;
        }
    }
}

// Batched GPU-side sparse distribution kernels for speculative draft/verify
extern "C" __global__ void k_cap_logits_batch(
    float* logits, int vocab_size, int n_vecs, int* cand_cnt, float* total_sum
) {
    int v = blockIdx.y;
    if (v >= n_vecs) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cand_cnt[v] = 0;
        total_sum[v] = 0.0f;
    }
    float* lv = logits + (unsigned long long)v * vocab_size;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < vocab_size; i += gridDim.x * 256) {
        lv[i] = 30.0f * tanhf(lv[i] * (1.0f / 30.0f));
    }
}

extern "C" __global__ void k_apply_penalties_batch(
    float* logits, const GpuSampleCfg* cfg,
    const int* n_pen_b, const int* pen_ids_b, const float* pen_add_b, const unsigned char* pen_rep_b,
    int max_pen, int vocab_size
) {
    int v = blockIdx.x;
    int n_pen = n_pen_b[v];
    if (n_pen <= 0) return;
    float rp = cfg->repeat_penalty;
    float* lv = logits + (unsigned long long)v * vocab_size;
    const int* pids = pen_ids_b + v * max_pen;
    const float* padd = pen_add_b + v * max_pen;
    const unsigned char* prep = pen_rep_b + v * max_pen;
    for (int i = threadIdx.x; i < n_pen; i += 256) {
        int id = pids[i];
        if (id >= 0 && id < vocab_size) {
            float val = lv[id];
            if (prep[i]) val = (val > 0.0f) ? (val / rp) : (val * rp);
            val -= padd[i];
            lv[id] = val;
        }
    }
}

extern "C" __global__ void k_sample_collect_batch(
    const float* logits, const int* best_ids, const GpuSampleCfg* cfg, int vocab_size, int n_vecs,
    int* cand_cnt, int* cand_ids, float* cand_w, float* total_sum
) {
    int v = blockIdx.y;
    if (v >= n_vecs) return;
    float temp = cfg->temp;
    int want_prob = cfg->want_prob;
    if (temp <= 0.0f && !want_prob) return;
    const float* lv = logits + (unsigned long long)v * vocab_size;
    float max_l = lv[best_ids[v]];
    float t_eff = (temp > 0.0f) ? temp : 1.0f;
    float inv_t = 1.0f / t_eff;
    float min_thresh = (cfg->min_p > 0.0f && temp > 0.0f)
        ? (max_l + t_eff * logf(cfg->min_p))
        : (max_l - 12.0f * t_eff);
    float sum_cut = max_l - 20.0f * t_eff;
    int* cids = cand_ids + v * 1024;
    float* cw = cand_w + v * 1024;
    int* ccnt = cand_cnt + v;
    float local_sum = 0.0f;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < vocab_size; i += gridDim.x * 256) {
        float val = lv[i];
        if (val >= sum_cut) {
            float w = expf((val - max_l) * inv_t);
            local_sum += w;
            if (temp > 0.0f && val >= min_thresh) {
                int idx = atomicAdd(ccnt, 1);
                if (idx < 1024) {
                    cids[idx] = i;
                    cw[idx] = w;
                }
            }
        }
    }
    float bs = block_sum_256(local_sum);
    if (threadIdx.x == 0 && bs > 0.0f) atomicAdd(total_sum + v, bs);
}

extern "C" __global__ void k_sample_sort_norm_batch(
    const GpuSampleCfg* cfg, int* cand_cnt, int* cand_ids, float* cand_w,
    const float* total_sum, const int* best_ids, float* best_prob_b
) {
    int v = blockIdx.x;
    int* cids = cand_ids + v * 1024;
    float* cw = cand_w + v * 1024;
    if (cfg->temp <= 0.0f) {
        if (threadIdx.x == 0) {
            cand_cnt[v] = 1;
            cids[0] = best_ids[v];
            cw[0] = 1.0f;
            float ts = total_sum[v];
            best_prob_b[v] = (cfg->want_prob && ts > 0.0f) ? (1.0f / ts) : 1.0f;
        }
        return;
    }
    int n = cand_cnt[v];
    if (n <= 0) {
        if (threadIdx.x == 0) {
            cand_cnt[v] = 1;
            cids[0] = best_ids[v];
            cw[0] = 1.0f;
            best_prob_b[v] = 1.0f;
        }
        return;
    }
    if (n > 1024) {
        if (threadIdx.x == 0) cand_cnt[v] = -1;
        return;
    }
    int P = 2;
    while (P < n && P < 1024) P <<= 1;
    __shared__ float sw[1024];
    __shared__ int si[1024];
    for (int i = threadIdx.x; i < P; i += 256) {
        if (i < n) {
            sw[i] = cw[i];
            si[i] = cids[i];
        } else {
            sw[i] = -1.0f;
            si[i] = 0;
        }
    }
    __syncthreads();
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < P; i += 256) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) != 0);
                    if ((asc && sw[i] > sw[ixj]) || (!asc && sw[i] < sw[ixj])) {
                        float tw = sw[i]; sw[i] = sw[ixj]; sw[ixj] = tw;
                        int ti = si[i]; si[i] = si[ixj]; si[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    __shared__ int s_keep;
    __shared__ float s_inv_sum;
    if (threadIdx.x == 0) {
        double csum = 0.0;
        for (int i = 0; i < n; ++i) csum += (double)sw[i];
        int keep = n;
        if (cfg->top_p < 1.0f && csum > 0.0) {
            double cum = 0.0;
            for (int i = 0; i < n; ++i) {
                cum += (double)sw[i] / csum;
                if (cum >= (double)cfg->top_p) { keep = i + 1; break; }
            }
            if (keep < 1) keep = 1;
        }
        double ksum = 0.0;
        for (int i = 0; i < keep; ++i) ksum += (double)sw[i];
        s_keep = keep;
        s_inv_sum = (ksum > 0.0) ? (float)(1.0 / ksum) : 1.0f;
        cand_cnt[v] = keep;
        best_prob_b[v] = (total_sum[v] > 0.0f) ? (sw[0] / total_sum[v]) : 1.0f;
    }
    __syncthreads();
    int keep = s_keep;
    float inv_sum = s_inv_sum;
    for (int i = threadIdx.x; i < keep; i += 256) {
        cids[i] = si[i];
        cw[i] = sw[i] * inv_sum;
    }
    __syncthreads();
}

// Draft (FERMSPC1) kernels
extern "C" __global__ void k_draft_mix(
    const float* taps_Bx4xH, const unsigned short* tn0, const unsigned short* tn1,
    const unsigned short* tn2, const unsigned short* tn3,
    const float* fuse_ch_w, int row, const unsigned short* norm_w, float* out
) {
    int b = blockIdx.x;
    const unsigned short* tns[4] = {tn0, tn1, tn2, tn3};
    __shared__ float acc[N2_HIDDEN];
    for (int c = threadIdx.x; c < N2_HIDDEN; c += 256) acc[c] = 0.0f;
    __syncthreads();
    for (int t = 0; t < 4; ++t) {
        const float* tp = taps_Bx4xH + (b * 4 + t) * N2_HIDDEN;
        float ss = 0.0f;
        for (int c = threadIdx.x; c < N2_HIDDEN; c += 256) { float v = tp[c]; ss += v * v; }
        ss = block_sum_256(ss);
        float inv = rsqrtf(ss / (float)(N2_HIDDEN) + 1e-6f);
        const float* fw = fuse_ch_w + (row * 4 + t) * N2_HIDDEN;
        const unsigned short* tw = tns[t];
        for (int c = threadIdx.x; c < N2_HIDDEN; c += 256) {
            acc[c] += (tp[c] * inv * bf16_to_f32(tw[c])) * fw[c];
        }
        __syncthreads();
    }
    float ss = 0.0f;
    for (int c = threadIdx.x; c < N2_HIDDEN; c += 256) { float v = acc[c]; ss += v * v; }
    ss = block_sum_256(ss);
    float inv = rsqrtf(ss / (float)(N2_HIDDEN) + 1e-6f);
    float* ot = out + b * N2_HIDDEN;
    for (int c = threadIdx.x; c < N2_HIDDEN; c += 256) ot[c] = acc[c] * inv * bf16_to_f32(norm_w[c]);
}

extern "C" __global__ void k_draft_gate_combine(
    float* x, const float* emb, const unsigned short* sb,
    const float* rhs, const unsigned short* gate_w
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c < N2_HIDDEN) x[c] = emb[c] + bf16_to_f32(sb[c]) + bf16_to_f32(gate_w[c]) * rhs[c];
}

extern "C" __global__ void k_draft_rope(float* x, int n_heads, int pos0, const int* pos0_ptr) {
    // gridDim = (n_heads, B), blockDim = 64 (pairs d, d+64)
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int pos = (pos0_ptr ? *pos0_ptr : pos0) + t;
    float angle = (float)pos / powf(1000000.0f, (2.0f * d) / (float)(N2_HEAD_DIM));
    float cs, sn;
    sincosf(angle, &sn, &cs);
    float* xh = x + (t * n_heads + h) * N2_HEAD_DIM;
    float x0 = xh[d], x1 = xh[d + 64];
    xh[d]      = x0 * cs - x1 * sn;
    xh[d + 64] = x1 * cs + x0 * sn;
}

extern "C" __global__ void k_store_fp16_at(
    const float* k_in, const float* v_in,
    unsigned short* ck_fp16, unsigned short* cv_fp16, int slot
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= N2_KV_DIM) return;
    ck_fp16[slot * N2_KV_DIM + c] = f32_to_fp16(k_in[c]);
    cv_fp16[slot * N2_KV_DIM + c] = f32_to_fp16(v_in[c]);
}

extern "C" __global__ void k_draft_store_ctx_fp16(
    const float* k_in, const float* v_in,
    unsigned short* ck_fp16, unsigned short* cv_fp16, unsigned char* valid,
    int pos0, int win
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (c >= N2_KV_DIM) return;
    int slot = (pos0 + t) % win;
    ck_fp16[slot * N2_KV_DIM + c] = f32_to_fp16(k_in[t * N2_KV_DIM + c]);
    cv_fp16[slot * N2_KV_DIM + c] = f32_to_fp16(v_in[t * N2_KV_DIM + c]);
    if (c == 0) valid[slot] = 1;
}

extern "C" __global__ void k_draft_attn_fp16(
    const float* q, const unsigned short* ck_fp16, const unsigned short* cv_fp16,
    const unsigned char* valid, float* attn_out, int win, int step_idx
) {
    // gridDim = 24 heads, blockDim = 128 (4 warps)
    int head = blockIdx.x;
    int kv_h = head / N2_GQA_RATIO;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d_base = lane * 4;
    const float* qh = q + head * N2_HEAD_DIM;
    float q0 = qh[d_base + 0], q1 = qh[d_base + 1], q2 = qh[d_base + 2], q3 = qh[d_base + 3];

    float mw = -1e30f, lw = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    int total_slots = win + step_idx + 1;
    const float inv_sq = N2_INV_SQRT_HD;
    for (int s = wid; s < total_slots; s += 4) {
        if (s < win && !valid[s]) continue;
        const unsigned short* kh = ck_fp16 + (s * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + d_base;
        const unsigned short* vh = cv_fp16 + (s * N2_N_KV_HEADS + kv_h) * N2_HEAD_DIM + d_base;
        float k0 = fp16_to_f32(kh[0]), k1 = fp16_to_f32(kh[1]), k2 = fp16_to_f32(kh[2]), k3 = fp16_to_f32(kh[3]);
        float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        float score = __shfl_sync(0xFFFFFFFFu, dot * inv_sq, 0);
        float v0 = fp16_to_f32(vh[0]), v1 = fp16_to_f32(vh[1]), v2 = fp16_to_f32(vh[2]), v3 = fp16_to_f32(vh[3]);
        float m_new = fmaxf(mw, score);
        float alpha = expf(mw - m_new);
        float beta = expf(score - m_new);
        o0 = o0 * alpha + beta * v0;
        o1 = o1 * alpha + beta * v1;
        o2 = o2 * alpha + beta * v2;
        o3 = o3 * alpha + beta * v3;
        lw = lw * alpha + beta;
        mw = m_new;
    }

    __shared__ float sm[4], sl[4], so[4][N2_HEAD_DIM];
    if (lane == 0) { sm[wid] = mw; sl[wid] = lw; }
    so[wid][d_base + 0] = o0; so[wid][d_base + 1] = o1; so[wid][d_base + 2] = o2; so[wid][d_base + 3] = o3;
    __syncthreads();
    float mg = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float a0 = expf(sm[0] - mg), a1 = expf(sm[1] - mg), a2 = expf(sm[2] - mg), a3 = expf(sm[3] - mg);
    float lg = sl[0] * a0 + sl[1] * a1 + sl[2] * a2 + sl[3] * a3;
    int d = threadIdx.x;
    attn_out[head * N2_HEAD_DIM + d] = (so[0][d] * a0 + so[1][d] * a1 + so[2][d] * a2 + so[3][d] * a3) / lg;
}

extern "C" __global__ void k_swiglu(float* gate, const float* up, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) gate[i] = silu_f(gate[i]) * up[i];
}

// Generic engine-agnostic hyb_l16_tb kernels (parameterized by rows, cols, rate r)
extern "C" __global__ void k_dequant_hyb_mat(
    const unsigned char* __restrict__ packed, const unsigned short* __restrict__ alpha,
    const unsigned int* __restrict__ lut_u32, float* __restrict__ out_f32,
    int rows, int cols, int r
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    int ti = blockIdx.y;

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    for (int i = threadIdx.x; i < N2_HYB_LUT_U32; i += blockDim.x) s_lut[i] = lut_u32[i];
    __syncthreads();
    if (row >= rows) return;

    int n_tiles = cols / 576;
    if (ti >= n_tiles) return;
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * (unsigned long long)n_tiles;
    const unsigned char* __restrict__ rp = packed + (unsigned long long)row * row_bytes + (unsigned long long)ti * tile_bytes;
    float a = fp16_to_f32(alpha[row]) * 0.027777777777777776f;

    unsigned int w0, w1;
    trellis_load_warp(rp, nbytes, lane, w0, w1);
    float* __restrict__ dst = out_f32 + (unsigned long long)row * cols + ti * 576;
    for (int st = lane; st < 160; st += 32) {
        int st_clamped = (st < 144) ? st : 0;
        unsigned short s = trellis_state_warp(w0, w1, r, total_bits, st_clamped);
        if (st < 144) {
            int q4 = decode_hyb_i8(s_lut, s);
            int c4 = st * 4;
            dst[c4 + 0] = (float)(signed char)(q4 & 0xFF) * a;
            dst[c4 + 1] = (float)(signed char)((q4 >> 8) & 0xFF) * a;
            dst[c4 + 2] = (float)(signed char)((q4 >> 16) & 0xFF) * a;
            dst[c4 + 3] = (float)(signed char)((q4 >> 24) & 0xFF) * a;
        }
    }
}

extern "C" __global__ void k_hyb_matvec_i8(
    const unsigned char* __restrict__ packed, const unsigned short* __restrict__ alpha,
    const unsigned int* __restrict__ lut_u32,
    const int* __restrict__ x_q8, float x_sc, float* __restrict__ out_f32,
    int rows, int cols, int r
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;

    __shared__ unsigned int s_lut[N2_HYB_LUT_U32];
    for (int i = threadIdx.x; i < N2_HYB_LUT_U32; i += blockDim.x) s_lut[i] = lut_u32[i];
    __syncthreads();
    if (row >= rows) return;

    int n_tiles = cols / 576;
    int nbytes = 18 * r;
    int total_bits = nbytes * 8;
    unsigned long long tile_bytes = (unsigned long long)nbytes;
    unsigned long long row_bytes = tile_bytes * (unsigned long long)n_tiles;
    const unsigned char* __restrict__ rp = packed + (unsigned long long)row * row_bytes;
    float a = fp16_to_f32(alpha[row]) * 0.027777777777777776f * x_sc;

    int acc = 0;
    for (int ti = 0; ti < n_tiles; ++ti) {
        unsigned int w0, w1;
        trellis_load_warp(rp + (unsigned long long)ti * tile_bytes, nbytes, lane, w0, w1);
        int base_c = ti * 144;
        for (int st = lane; st < 160; st += 32) {
            int st_clamped = (st < 144) ? st : 0;
            unsigned short s = trellis_state_warp(w0, w1, r, total_bits, st_clamped);
            if (st < 144) {
                int wq = decode_hyb_i8(s_lut, s);
                acc = dp4a_s32(wq, x_q8[base_c + st], acc);
            }
        }
    }
    acc = warp_sum_i32(acc);
    if (lane == 0) out_f32[row] = (float)acc * a;
}

extern "C" __global__ void k_gemm_q8_t32_dp4a(
    const unsigned char* __restrict__ raw_ptr, const float* __restrict__ X, float* __restrict__ out, int rows, int cols, int B
) {
#if __CUDA_ARCH__ >= 610
    // sm_61+ dp4a variant of k_gemm_q8_t32 for q8_g64 weights ((cols & 63) == 0, cols >= 128).
    // Grid: ((rows + 15) / 16, (B + 31) / 32), Block: 256 (16 half-warps = 16 rows).
    // On-the-fly symmetric int8 activation quantization per 64-element group matching q8_g64 scales.
    // Uses dp4a.u32.s32 so u8 weights in [0, 255] never overflow signed char (-127 bias folded into id).
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hwid = threadIdx.x >> 4;
    const int hlane = threadIdx.x & 15;
    const int r = blockIdx.x * 16 + hwid;
    const int t0 = blockIdx.y * 32;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 32) t_cnt = 32;

    __shared__ __align__(16) int sx_q8[2][32][64];
    __shared__ float sx_sc[32][8];
    __shared__ int sx_neg127[32][16];

    const unsigned char* __restrict__ q_row = raw_ptr + (unsigned long long)r * (unsigned long long)cols;
    const unsigned short* __restrict__ sc_row = (const unsigned short*)(raw_ptr + (unsigned long long)rows * (unsigned long long)cols) + (unsigned long long)r * (unsigned long long)(cols >> 6);
    const int n_grp = cols >> 6;
    const int n_steps = (n_grp + 7) >> 3;
    float acc[32] = {};

    for (int p = 0; p < n_steps; ++p) {
        const int g_base = p << 3;
        int g_cnt = n_grp - g_base;
        if (g_cnt > 8) g_cnt = 8;
        const int c_off = g_base << 6;

        // Quantize up to 32 tokens x 512 cols (8 groups of 64) to int8 with per-64-group scale.
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int g_local = (s << 1) + (lane >> 4);
            const int plane = (lane >> 3) & 1;
            const int sub = (lane >> 2) & 1;
            const int sub_int = lane & 7;
            const int c = c_off + (s << 7) + (lane << 2);
            const bool g_ok = (g_local < g_cnt);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int k = wid + (m << 3);
                float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (k < t_cnt && g_ok) {
                    xv = *reinterpret_cast<const float4*>(X + (unsigned long long)(t0 + k) * (unsigned long long)cols + c);
                }
                float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const float xs = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                const int xq = pack4_i8(xv, inv_s);
                int s4;
                asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(s4) : "r"(0x01010101u), "r"(xq), "r"(0));
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 8);
                if (k < t_cnt && g_ok) {
                    sx_q8[plane][k][(g_local << 3) + sub_int] = xq;
                    if ((lane & 11) == 0) sx_neg127[k][(g_local << 1) + sub] = -127 * s4;
                    if ((lane & 15) == 0) sx_sc[k][g_local] = xs;
                }
            }
        }
        __syncthreads();

        const int g_local = hlane >> 1;
        const int sub = hlane & 1;
        if (r < rows && g_local < g_cnt) {
            const int g = g_base + g_local;
            const float ws = fp16_to_f32(sc_row[g]);
            const uint4 u0 = *reinterpret_cast<const uint4*>(q_row + (g << 6) + (sub << 4));
            const uint4 u1 = *reinterpret_cast<const uint4*>(q_row + (g << 6) + 32 + (sub << 4));
            for (int k = 0; k < t_cnt; ++k) {
                const uint4 x0 = *reinterpret_cast<const uint4*>(&sx_q8[0][k][hlane << 2]);
                const uint4 x1 = *reinterpret_cast<const uint4*>(&sx_q8[1][k][hlane << 2]);
                int id = sx_neg127[k][hlane];
                asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u0.x), "r"((int)x0.x), "r"(id));
                asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u0.y), "r"((int)x0.y), "r"(id));
                asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u0.z), "r"((int)x0.z), "r"(id));
                asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u0.w), "r"((int)x0.w), "r"(id));
                asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u1.x), "r"((int)x1.x), "r"(id));
                asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u1.y), "r"((int)x1.y), "r"(id));
                asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u1.z), "r"((int)x1.z), "r"(id));
                asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u1.w), "r"((int)x1.w), "r"(id));
                acc[k] += (float)id * (ws * sx_sc[k][g_local]);
            }
        }
        __syncthreads();
    }

    for (int k = 0; k < t_cnt; ++k) {
        float s = acc[k];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (r < rows && hlane == 0) out[(unsigned long long)(t0 + k) * (unsigned long long)rows + r] = s;
    }
#endif
}

extern "C" __global__ void k_gemm_q8_c64_dp4a(
    const unsigned char* __restrict__ raw_ptr, const float* __restrict__ X, float* __restrict__ out, int rows, int cols, int B
) {
#if __CUDA_ARCH__ >= 610
    // sm_61+ dp4a GEMM for q8_g64 weights with cols == 64 (e.g. message-gate projections).
    // Grid: ((rows + 127) / 128, (B + 31) / 32), Block: 256 (2 threads/row, 8 dp4a per i2f).
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t0 = blockIdx.y * 32;
    if (t0 >= B) return;
    int t_cnt = B - t0;
    if (t_cnt > 32) t_cnt = 32;

    __shared__ __align__(16) int sx_q8[2][32][8];
    __shared__ float sx_sc[32];
    __shared__ int sx_neg127[32][2];

    const int t_local = lane >> 4;
    const int hlane = lane & 15;
    const int plane = hlane >> 3;
    const int sub_q = (hlane >> 2) & 1;
    const int sub_int = hlane & 7;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int k = (wid << 1) + t_local + (m << 4);
        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (k < t_cnt) {
            xv = *reinterpret_cast<const float4*>(X + (unsigned long long)(t0 + k) * 64ull + (hlane << 2));
        }
        float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float xs = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        const int xq = pack4_i8(xv, inv_s);
        int s4;
        asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(s4) : "r"(0x01010101u), "r"(xq), "r"(0));
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2);
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 8);
        if (k < t_cnt) {
            sx_q8[plane][k][sub_int] = xq;
            if ((hlane & 11) == 0) sx_neg127[k][sub_q] = -127 * s4;
            if (hlane == 0) sx_sc[k] = xs;
        }
    }
    __syncthreads();

    const int r = blockIdx.x * 128 + (threadIdx.x >> 1);
    const int sub = threadIdx.x & 1;
    float acc[32] = {};
    if (r < rows) {
        const unsigned char* __restrict__ q_row = raw_ptr + (unsigned long long)r * 64ull;
        const unsigned short* __restrict__ sc_ptr = (const unsigned short*)(raw_ptr + (unsigned long long)rows * 64ull);
        const float ws = fp16_to_f32(sc_ptr[r]);
        const uint4 u0 = *reinterpret_cast<const uint4*>(q_row + (sub << 4));
        const uint4 u1 = *reinterpret_cast<const uint4*>(q_row + 32 + (sub << 4));
        for (int k = 0; k < t_cnt; ++k) {
            const uint4 x0 = *reinterpret_cast<const uint4*>(&sx_q8[0][k][sub << 2]);
            const uint4 x1 = *reinterpret_cast<const uint4*>(&sx_q8[1][k][sub << 2]);
            int id = sx_neg127[k][sub];
            asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u0.x), "r"((int)x0.x), "r"(id));
            asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u0.y), "r"((int)x0.y), "r"(id));
            asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u0.z), "r"((int)x0.z), "r"(id));
            asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u0.w), "r"((int)x0.w), "r"(id));
            asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u1.x), "r"((int)x1.x), "r"(id));
            asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u1.y), "r"((int)x1.y), "r"(id));
            asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u1.z), "r"((int)x1.z), "r"(id));
            asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(id) : "r"(u1.w), "r"((int)x1.w), "r"(id));
            acc[k] = (float)id * (ws * sx_sc[k]);
        }
    }
    for (int k = 0; k < t_cnt; ++k) {
        float s = acc[k] + __shfl_xor_sync(0xFFFFFFFFu, acc[k], 1);
        if (r < rows && sub == 0) out[(unsigned long long)(t0 + k) * (unsigned long long)rows + r] = s;
    }
#endif
}
)CU";
