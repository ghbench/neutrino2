#include "fermion_v51.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <zlib.h>
#include <nlohmann/json.hpp>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fermion {

static const float NF3_C[8] = {
    -2.15194559f, -1.34390926f, -0.75600529f, -0.24509420f,
     0.24509420f,  0.75600529f,  1.34390926f,  2.15194559f
};
static const float NF4_C[16] = {
    -2.73258948f, -2.06901717f, -1.61804640f, -1.25623119f,
    -0.94234049f, -0.65675908f, -0.38804829f, -0.12839501f,
     0.12839501f,  0.38804829f,  0.65675908f,  0.94234049f,
     1.25623119f,  1.61804640f,  2.06901717f,  2.73258948f
};
static const float NF5_C[32] = {
    -3.26175833f, -2.69228292f, -2.31898665f, -2.03002453f,
    -1.78854859f, -1.57753539f, -1.38761365f, -1.21301925f,
    -1.04991639f, -0.89559478f, -0.74804252f, -0.60570031f,
    -0.46731150f, -0.33182400f, -0.19832270f, -0.06598050f,
     0.06598050f,  0.19832270f,  0.33182400f,  0.46731150f,
     0.60570031f,  0.74804252f,  0.89559478f,  1.04991639f,
     1.21301925f,  1.38761365f,  1.57753539f,  1.78854859f,
     2.03002453f,  2.31898665f,  2.69228292f,  3.26175833f
};

static float FP16_LUT[65536];
static bool FP16_LUT_INIT = false;

static void ensure_fp16_lut() {
    if (FP16_LUT_INIT) return;
    for (uint32_t h = 0; h < 65536; ++h) {
        uint32_t s = (h & 0x8000u) << 16;
        uint32_t e = (h & 0x7C00u) >> 10;
        uint32_t m = (h & 0x03FFu);
        uint32_t out = 0;
        if (e == 0) {
            if (m == 0) out = s;
            else {
                e = 127 - 14;
                while ((m & 0x0400u) == 0) { m <<= 1; e--; }
                m &= 0x03FFu;
                out = s | (e << 23) | (m << 13);
            }
        } else if (e == 31) {
            out = s | 0x7F800000u | (m << 13);
        } else {
            out = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
        std::memcpy(&FP16_LUT[h], &out, sizeof(float));
    }
    FP16_LUT_INIT = true;
}

float fp16_to_fp32(uint16_t h) {
    if (!FP16_LUT_INIT) ensure_fp16_lut();
    return FP16_LUT[h];
}

float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t mix16_bijective(uint16_t x) {
    x = static_cast<uint16_t>((x ^ (x >> 8)) * 0x88b5u);
    x = static_cast<uint16_t>((x ^ (x >> 7)) * 0xdb2du);
    return static_cast<uint16_t>(x ^ (x >> 9));
}

void expand_hyb_l16_table(const int8_t* lut_i8_1024x4, float sigma, std::vector<float>& out_65536x4) {
    out_65536x4.resize(65536 * 4);
    for (int s = 0; s < 65536; ++s) {
        uint16_t m = mix16_bijective(static_cast<uint16_t>(s));
        int idx = m & 1023;
        int shift = (m >> 14) & 3;
        int signs = (m >> 10) & 15;
        for (int c = 0; c < 4; ++c) {
            float v = static_cast<float>(lut_i8_1024x4[idx * 4 + ((c + shift) & 3)]) / sigma;
            out_65536x4[s * 4 + c] = (signs & (1 << c)) ? -v : v;
        }
    }
}

void r3_signs(int li, const std::string& name, int cols, std::vector<float>& out_signs) {
    static std::unordered_map<std::string, std::vector<float>> cache;
    std::string key = std::to_string(li) + ":" + name;
    auto it = cache.find(key);
    if (it != cache.end() && static_cast<int>(it->second.size()) == cols) {
        out_signs = it->second;
        return;
    }
    uint32_t seed = static_cast<uint32_t>(crc32(0, reinterpret_cast<const Bytef*>(key.data()), static_cast<uInt>(key.size())));
    std::mt19937 rng(seed);
    out_signs.resize(cols);
    for (int i = 0; i < cols; ++i) {
        // Matches PyTorch CPU uniform_real<float>: low 24 bits (val & 0xFFFFFF) / 2^24 < 0.5 -> -1.0 else +1.0
        out_signs[i] = ((rng() & 0x800000u) == 0) ? -1.0f : 1.0f;
    }
    cache[key] = out_signs;
}

void rot_ortho_q(int li, const std::string& name, int k, std::vector<float>& out_q) {
    static std::unordered_map<std::string, std::vector<float>> cache;
    std::string key = "v51_Q:" + std::to_string(li) + ":" + name + ":" + std::to_string(k);
    auto it = cache.find(key);
    if (it != cache.end() && static_cast<int>(it->second.size()) == k * k) {
        out_q = it->second;
        return;
    }
    uint32_t seed = static_cast<uint32_t>(crc32(0, reinterpret_cast<const Bytef*>(key.data()), static_cast<uInt>(key.size())));
    std::mt19937 rng(seed);
    auto rand_f64 = [&]() -> double {
        uint64_t r1 = rng();
        uint64_t r2 = rng();
        uint64_t v = (r1 << 32) | r2;
        return static_cast<double>(v & ((1ULL << 53) - 1)) * (1.0 / static_cast<double>(1ULL << 53));
    };
    const int n = k * k;
    std::vector<double> A(n, 0.0);
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    // PyTorch normal_fill: fill16 chunks, then for size >= 16 with remainder, consume remainder uniforms and fill16(dst + n - 16)
    auto fill16 = [&](double* dst) {
        double buf[16];
        for (int j = 0; j < 16; ++j) buf[j] = rand_f64();
        for (int j = 0; j < 8; ++j) {
            double u1 = 1.0 - buf[j];
            if (u1 <= 1e-15) u1 = 1e-15;
            double u2 = buf[j + 8];
            double r = std::sqrt(-2.0 * std::log(u1));
            dst[j] = r * std::cos(TWO_PI * u2);
            dst[j + 8] = r * std::sin(TWO_PI * u2);
        }
    };
    if (n >= 16) {
        int idx = 0;
        while (idx + 16 <= n) {
            fill16(A.data() + idx);
            idx += 16;
        }
        if (idx < n) {
            for (int r = idx; r < n; ++r) (void)rand_f64();
            fill16(A.data() + n - 16);
        }
    } else {
        for (int idx = 0; idx < n; idx += 2) {
            double u2 = rand_f64();
            double u1 = 1.0 - rand_f64();
            if (u1 <= 1e-15) u1 = 1e-15;
            double r = std::sqrt(-2.0 * std::log(u1));
            A[idx] = r * std::cos(TWO_PI * u2);
            if (idx + 1 < n) A[idx + 1] = r * std::sin(TWO_PI * u2);
        }
    }
    // Modified Gram-Schmidt QR with canonical positive diagonal of R
    std::vector<double> Q(n, 0.0);
    for (int j = 0; j < k; ++j) {
        std::vector<double> v(k);
        for (int i = 0; i < k; ++i) v[i] = A[i * k + j];
        for (int p = 0; p < j; ++p) {
            double dot = 0.0;
            for (int i = 0; i < k; ++i) dot += Q[i * k + p] * v[i];
            for (int i = 0; i < k; ++i) v[i] -= dot * Q[i * k + p];
        }
        double norm = 0.0;
        for (int i = 0; i < k; ++i) norm += v[i] * v[i];
        norm = std::sqrt(norm);
        double inv = (norm > 1e-15) ? (1.0 / norm) : 0.0;
        for (int i = 0; i < k; ++i) Q[i * k + j] = v[i] * inv;
    }
    out_q.resize(n);
    for (int i = 0; i < n; ++i) out_q[i] = static_cast<float>(Q[i]);
    cache[key] = out_q;
}

void sylvester_hadamard_vec(float* x, int n, int block_size) {
    const float inv_sqrt_b = 1.0f / std::sqrt(static_cast<float>(block_size));
    for (int base = 0; base < n; base += block_size) {
        for (int len = 1; len < block_size; len <<= 1) {
            for (int i = 0; i < block_size; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float u = x[base + i + j];
                    float v = x[base + i + j + len];
                    x[base + i + j] = u + v;
                    x[base + i + j + len] = u - v;
                }
            }
        }
        for (int i = 0; i < block_size; ++i) x[base + i] *= inv_sqrt_b;
    }
}

void r3_apply_vec(float* x, int li, const std::string& name, int cols, bool inv, int block_size) {
    std::vector<float> signs;
    r3_signs(li, name, cols, signs);
    int k = cols / block_size;
    std::vector<float> Q;
    if (k > 1) rot_ortho_q(li, name, k, Q);

    if (!inv) {
        for (int i = 0; i < cols; ++i) x[i] *= signs[i];
        sylvester_hadamard_vec(x, cols, block_size);
        if (k > 1) {
            std::vector<float> tmp(cols, 0.0f);
            for (int r = 0; r < k; ++r) {
                for (int m = 0; m < k; ++m) {
                    float qrm = Q[r * k + m];
                    for (int j = 0; j < block_size; ++j) {
                        tmp[r * block_size + j] += qrm * x[m * block_size + j];
                    }
                }
            }
            std::memcpy(x, tmp.data(), cols * sizeof(float));
        }
    } else {
        if (k > 1) {
            std::vector<float> tmp(cols, 0.0f);
            for (int r = 0; r < k; ++r) {
                for (int m = 0; m < k; ++m) {
                    float qmr = Q[m * k + r]; // Q^T
                    for (int j = 0; j < block_size; ++j) {
                        tmp[r * block_size + j] += qmr * x[m * block_size + j];
                    }
                }
            }
            std::memcpy(x, tmp.data(), cols * sizeof(float));
        }
        sylvester_hadamard_vec(x, cols, block_size);
        for (int i = 0; i < cols; ++i) x[i] *= signs[i];
    }
}

void unpack_trellis_tb(const uint8_t* packed, int r, int T, int L, uint16_t* out_states) {
    // Fast 64-bit sliding window (tail-biting L=16 over T*r bits, MSB-first per byte)
    const int nbytes = (T * r) >> 3; // 18 * r when T=144
    // Pad tail-biting wrap (last 2 bytes before byte 0, plus first 4 bytes after end)
    uint8_t ring[160];
    ring[0] = packed[nbytes - 2];
    ring[1] = packed[nbytes - 1];
    std::memcpy(ring + 2, packed, nbytes);
    ring[2 + nbytes] = packed[0];
    ring[3 + nbytes] = packed[1];

    int bit_pos = 16 - (L - r); // start bit inside ring[0..]
    for (int t = 0; t < T; ++t) {
        int bo = bit_pos >> 3;
        int sh = bit_pos & 7;
        uint32_t w = (static_cast<uint32_t>(ring[bo]) << 16) |
                     (static_cast<uint32_t>(ring[bo + 1]) << 8) |
                      static_cast<uint32_t>(ring[bo + 2]);
        out_states[t] = static_cast<uint16_t>((w >> (8 - sh)) & 0xFFFFu);
        bit_pos += r;
    }
}

void unpack_nbits_lsb(const uint8_t* packed, int n, int bits, uint8_t* out) {
    const uint32_t mask = (1u << bits) - 1u;
    for (int i = 0; i < n; ++i) {
        int bit_off = i * bits;
        int byte_off = bit_off >> 3;
        int shift = bit_off & 7;
        uint32_t v = packed[byte_off] | (static_cast<uint32_t>(packed[byte_off + 1]) << 8);
        out[i] = static_cast<uint8_t>((v >> shift) & mask);
    }
}

static inline const float* nf_table(int bits) {
    return (bits == 3) ? NF3_C : (bits == 5 ? NF5_C : NF4_C);
}

void dequant_nf_row(const uint8_t* q_row, const uint16_t* sc_row, int cols, int bits, int gsize, float* out) {
    if (bits == 4) {
        const int half_g = gsize / 2;
        for (int g = 0; g < cols / gsize; ++g) {
            float sc = fp16_to_fp32(sc_row[g]);
            const uint8_t* qp = q_row + g * half_g;
            float* op = out + g * gsize;
            for (int b = 0; b < half_g; ++b) {
                uint8_t byte = qp[b];
                op[2 * b]     = NF4_C[byte & 0x0Fu] * sc;
                op[2 * b + 1] = NF4_C[byte >> 4]    * sc;
            }
        }
        return;
    }
    const float* tbl = nf_table(bits);
    const uint32_t mask = (1u << bits) - 1u;
    for (int g = 0; g < cols / gsize; ++g) {
        float sc = fp16_to_fp32(sc_row[g]);
        int base = g * gsize;
        for (int i = 0; i < gsize; ++i) {
            int bit_off = (base + i) * bits;
            int bo = bit_off >> 3;
            uint32_t v = q_row[bo] | (static_cast<uint32_t>(q_row[bo + 1]) << 8);
            uint8_t idx = static_cast<uint8_t>((v >> (bit_off & 7)) & mask);
            out[base + i] = tbl[idx] * sc;
        }
    }
}

float vec_dot_nf_row(const uint8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int bits, int gsize) {
    if (bits == 4) {
        const int half_g = gsize / 2;
        float sum = 0.0f;
        for (int g = 0; g < cols / gsize; ++g) {
            float sc = fp16_to_fp32(sc_row[g]);
            const uint8_t* qp = q_row + g * half_g;
            const float* xp = x + g * gsize;
            float gsum = 0.0f;
            for (int b = 0; b < half_g; ++b) {
                uint8_t byte = qp[b];
                gsum += NF4_C[byte & 0x0Fu] * xp[2 * b] + NF4_C[byte >> 4] * xp[2 * b + 1];
            }
            sum += gsum * sc;
        }
        return sum;
    }
    const float* tbl = nf_table(bits);
    const uint32_t mask = (1u << bits) - 1u;
    float sum = 0.0f;
    for (int g = 0; g < cols / gsize; ++g) {
        float sc = fp16_to_fp32(sc_row[g]);
        float gsum = 0.0f;
        int base = g * gsize;
        for (int i = 0; i < gsize; ++i) {
            int bit_off = (base + i) * bits;
            int bo = bit_off >> 3;
            uint32_t v = q_row[bo] | (static_cast<uint32_t>(q_row[bo + 1]) << 8);
            uint8_t idx = static_cast<uint8_t>((v >> (bit_off & 7)) & mask);
            gsum += tbl[idx] * x[base + i];
        }
        sum += gsum * sc;
    }
    return sum;
}

void dequant_q8_g64(const int8_t* q, const uint16_t* sc, int n, int gsize, float* out) {
    const uint8_t* u = reinterpret_cast<const uint8_t*>(q);
    for (int g = 0; g < n / gsize; ++g) {
        float s = fp16_to_fp32(sc[g]);
        int base = g * gsize;
        for (int i = 0; i < gsize; ++i) out[base + i] = static_cast<float>(static_cast<int>(u[base + i]) - 127) * s;
    }
}

float vec_dot_q8_g64_row(const int8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize) {
    const uint8_t* u_row = reinterpret_cast<const uint8_t*>(q_row);
    float sum = 0.0f;
    for (int g = 0; g < cols / gsize; ++g) {
        float s = fp16_to_fp32(sc_row[g]);
        float gsum = 0.0f;
        int base = g * gsize;
        for (int i = 0; i < gsize; ++i) {
            gsum += static_cast<float>(static_cast<int>(u_row[base + i]) - 127) * x[base + i];
        }
        sum += gsum * s;
    }
    return sum;
}

void dequant_hyb_l16_tile(const uint8_t* tile_packed, int r, const float* cb_tbl, const uint16_t* alpha_576, float* out_576) {
    uint16_t states[144];
    unpack_trellis_tb(tile_packed, r, 144, 16, states);
    for (int t = 0; t < 144; ++t) {
        const float* cb = cb_tbl + static_cast<size_t>(states[t]) * 4;
        for (int c = 0; c < 4; ++c) {
            int idx = t * 4 + c;
            out_576[idx] = cb[c] * fp16_to_fp32(alpha_576[idx]);
        }
    }
}

float vec_dot_hyb_l16_tile(const uint8_t* tile_packed, int r, const float* cb_tbl, const uint16_t* alpha_576, const float* x_576) {
    uint16_t states[144];
    unpack_trellis_tb(tile_packed, r, 144, 16, states);
    float sum = 0.0f;
    for (int t = 0; t < 144; ++t) {
        const float* cb = cb_tbl + static_cast<size_t>(states[t]) * 4;
        for (int c = 0; c < 4; ++c) {
            int idx = t * 4 + c;
            sum += cb[c] * fp16_to_fp32(alpha_576[idx]) * x_576[idx];
        }
    }
    return sum;
}

static void init_vocab_index(const uint8_t* mapped, const TensorEntry& te, VocabIndex& out) {
    out.base = mapped + te.offset;
    out.meta = te;
    out.rank_in_tier.resize(te.vb_start);
    uint32_t cnt[4] = {0, 0, 0, 0};
    for (int t = 0; t < te.vb_start; ++t) {
        uint8_t tier = (out.base[t >> 2] >> ((t & 3) * 2)) & 3;
        out.rank_in_tier[t] = cnt[tier]++;
    }
    uint64_t tier_bytes = static_cast<uint64_t>(te.vb_start) / 4;
    uint64_t q4_bytes = static_cast<uint64_t>(te.n_q4) * (te.cols / 2 + (te.cols / te.q4_g) * 2);
    uint64_t q3_bytes = static_cast<uint64_t>(te.n_q3) * ((te.cols * 3) / 8 + (te.cols / te.q3_g) * 2);
    uint64_t tail_bytes = static_cast<uint64_t>(te.n_tail) * ((te.cols / 576) * 18 * te.tail_r + 2);
    out.off_q4 = tier_bytes;
    out.off_q3 = out.off_q4 + q4_bytes;
    out.off_tail = out.off_q3 + q3_bytes;
    out.off_vb = out.off_tail + tail_bytes;
}

void vocab_decode_row(const VocabIndex& v, int token_id, const float* vocab_cb, float* out_c) {
    const int C = v.meta.cols;
    if (token_id >= v.meta.vb_start) {
        int r = token_id - v.meta.vb_start;
        const uint16_t* bf = reinterpret_cast<const uint16_t*>(v.base + v.off_vb) + static_cast<size_t>(r) * C;
        for (int i = 0; i < C; ++i) out_c[i] = bf16_to_fp32(bf[i]);
        return;
    }
    uint8_t tier = (v.base[token_id >> 2] >> ((token_id & 3) * 2)) & 3;
    uint32_t rk = v.rank_in_tier[token_id];
    if (tier == 0) {
        uint64_t row_q_bytes = C / 2;
        uint64_t row_sc_bytes = (C / v.meta.q4_g) * 2;
        const uint8_t* q_ptr = v.base + v.off_q4 + static_cast<uint64_t>(rk) * row_q_bytes;
        const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(v.base + v.off_q4 + static_cast<uint64_t>(v.meta.n_q4) * row_q_bytes + static_cast<uint64_t>(rk) * row_sc_bytes);
        dequant_nf_row(q_ptr, sc_ptr, C, 4, v.meta.q4_g, out_c);
    } else if (tier == 1) {
        uint64_t row_q_bytes = (C * 3) / 8;
        uint64_t row_sc_bytes = (C / v.meta.q3_g) * 2;
        const uint8_t* q_ptr = v.base + v.off_q3 + static_cast<uint64_t>(rk) * row_q_bytes;
        const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(v.base + v.off_q3 + static_cast<uint64_t>(v.meta.n_q3) * row_q_bytes + static_cast<uint64_t>(rk) * row_sc_bytes);
        dequant_nf_row(q_ptr, sc_ptr, C, 3, v.meta.q3_g, out_c);
    } else {
        int n_tiles = C / 576;
        uint64_t row_p_bytes = static_cast<uint64_t>(n_tiles) * 18 * v.meta.tail_r;
        const uint8_t* p_ptr = v.base + v.off_tail + static_cast<uint64_t>(rk) * row_p_bytes;
        const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(v.base + v.off_tail + static_cast<uint64_t>(v.meta.n_tail) * row_p_bytes) + rk;
        float alpha = fp16_to_fp32(*a_ptr);
        for (int ti = 0; ti < n_tiles; ++ti) {
            uint16_t states[144];
            unpack_trellis_tb(p_ptr + ti * 18 * v.meta.tail_r, v.meta.tail_r, 144, 16, states);
            for (int t = 0; t < 144; ++t) {
                const float* cb = vocab_cb + static_cast<size_t>(states[t]) * 4;
                for (int c = 0; c < 4; ++c) out_c[ti * 576 + t * 4 + c] = cb[c] * alpha;
            }
        }
    }
}

bool WeightsFile::open(const std::string& path) {
    close();
    ensure_fp16_lut();
    constexpr size_t HEADER_W = 272736;
#ifdef _WIN32
    HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz; GetFileSizeEx(hf, &sz);
    mapped_size = static_cast<size_t>(sz.QuadPart);
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(hf);
    if (!hm) return false;
    mapped = static_cast<uint8_t*>(MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(hm);
    if (!mapped) return false;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0) { ::close(fd); return false; }
    mapped_size = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, mapped_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;
    mapped = static_cast<uint8_t*>(p);
#endif
    if (mapped_size < HEADER_W || std::memcmp(mapped, "FERMV510", 8) != 0) { close(); return false; }

    z_stream zs{};
    zs.next_in = mapped + 44;
    zs.avail_in = static_cast<uInt>(HEADER_W - 44);
    if (inflateInit(&zs) != Z_OK) { close(); return false; }
    std::string json_str;
    char buf[16384];
    int ret;
    do {
        zs.next_out = reinterpret_cast<Bytef*>(buf);
        zs.avail_out = sizeof(buf);
        ret = inflate(&zs, 0);
        if (json_str.size() < zs.total_out) json_str.append(buf, zs.total_out - json_str.size());
    } while (ret == Z_OK);
    inflateEnd(&zs);

    auto j = nlohmann::json::parse(json_str);
    format = j["format"].get<std::string>();
    uint64_t off = HEADER_W;
    for (auto& e : j["entries"]) {
        TensorEntry te;
        auto& k = e[0];
        te.key0 = k[0].get<std::string>();
        te.key1 = k[1].get<std::string>();
        te.kind = k[2].get<std::string>();
        te.offset = off;
        te.nbytes = e[1].get<uint64_t>();
        if (k.size() > 3 && k[3].is_object()) {
            auto& m = k[3];
            if (m.contains("mode")) te.mode = m["mode"].get<std::string>();
            if (m.contains("dtype")) te.dtype = m["dtype"].get<std::string>();
            if (m.contains("bits")) te.bits = m["bits"].get<int>();
            if (m.contains("gsize")) te.gsize = m["gsize"].get<int>();
            if (m.contains("NV")) te.nv = m["NV"].get<int>();
            if (m.contains("C")) te.cols = m["C"].get<int>();
            if (m.contains("vb_start")) te.vb_start = m["vb_start"].get<int>();
            if (m.contains("n_q4")) te.n_q4 = m["n_q4"].get<int>();
            if (m.contains("n_q3")) te.n_q3 = m["n_q3"].get<int>();
            if (m.contains("n_tail")) te.n_tail = m["n_tail"].get<int>();
            if (m.contains("tail_r")) te.tail_r = m["tail_r"].get<int>();
            if (m.contains("q4_g")) te.q4_g = m["q4_g"].get<int>();
            if (m.contains("q3_g")) te.q3_g = m["q3_g"].get<int>();
        }
        by_name[te.key0 + "|" + te.key1] = entries.size();
        entries.push_back(std::move(te));
        off += e[1].get<uint64_t>();
    }

    if (const auto* e_lut = find("lut", "exp_lut_i8")) {
        expand_hyb_l16_table(reinterpret_cast<const int8_t*>(ptr(e_lut)), 36.0f, exp_cb);
    }
    if (const auto* v_lut = find("lut", "vocab_lut_i8")) {
        expand_hyb_l16_table(reinterpret_cast<const int8_t*>(ptr(v_lut)), 36.0f, vocab_cb);
    }
    if (const auto* emb = find("embed", "vocab_v51")) init_vocab_index(mapped, *emb, embed_idx);
    if (const auto* hd = find("head", "vocab_v51")) init_vocab_index(mapped, *hd, head_idx);
    return true;
}

void WeightsFile::close() {
    if (mapped) {
#ifdef _WIN32
        UnmapViewOfFile(mapped);
#else
        munmap(mapped, mapped_size);
#endif
        mapped = nullptr;
        mapped_size = 0;
    }
}

const TensorEntry* WeightsFile::find(const std::string& k0, const std::string& k1) const {
    auto it = by_name.find(k0 + "|" + k1);
    return (it == by_name.end()) ? nullptr : &entries[it->second];
}

bool DraftFile::open(const std::string& path) {
    close();
    ensure_fp16_lut();
#ifdef _WIN32
    HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz; GetFileSizeEx(hf, &sz);
    mapped_size = static_cast<size_t>(sz.QuadPart);
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(hf);
    if (!hm) return false;
    mapped = static_cast<uint8_t*>(MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(hm);
    if (!mapped) return false;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0) { ::close(fd); return false; }
    mapped_size = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, mapped_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;
    mapped = static_cast<uint8_t*>(p);
#endif
    if (mapped_size < 64 || std::memcmp(mapped, "FERMSPC1", 8) != 0) { close(); return false; }

    // Same 44-byte preamble as FERMV510: 8B magic + 4B zlen + 32B sha256, then zlib JSON
    uint32_t zlen = 0;
    std::memcpy(&zlen, mapped + 8, 4);
    if (44ull + zlen > mapped_size) { close(); return false; }
    z_stream zs{};
    zs.next_in = mapped + 44;
    zs.avail_in = static_cast<uInt>(zlen);
    if (inflateInit(&zs) != Z_OK) { close(); return false; }
    std::string json_str;
    char buf[16384];
    int ret;
    do {
        zs.next_out = reinterpret_cast<Bytef*>(buf);
        zs.avail_out = sizeof(buf);
        ret = inflate(&zs, 0);
        if (json_str.size() < zs.total_out) json_str.append(buf, zs.total_out - json_str.size());
    } while (ret == Z_OK);
    inflateEnd(&zs);
    if (json_str.empty()) { close(); return false; }

    auto j = nlohmann::json::parse(json_str);
    uint64_t off = 44ull + zlen;
    uint64_t sum_sizes = 0;
    for (auto& e : j["entries"]) sum_sizes += e["size"].get<uint64_t>();
    if (mapped_size >= sum_sizes) off = mapped_size - sum_sizes;

    for (auto& e : j["entries"]) {
        DraftEntry de;
        de.name = e["name"].get<std::string>();
        de.nbytes = e["size"].get<uint64_t>();
        de.offset = off;
        if (e.contains("meta") && e["meta"].is_object()) {
            auto& m = e["meta"];
            if (m.contains("scheme")) de.scheme = m["scheme"].get<std::string>();
            if (m.contains("bits")) de.bits = m["bits"].get<int>();
            if (m.contains("gsize")) de.gsize = m["gsize"].get<int>();
            if (m.contains("shape")) de.shape = m["shape"].get<std::vector<int64_t>>();
        }
        by_name[de.name] = entries.size();
        entries.push_back(std::move(de));
        off += de.nbytes;
    }
    return true;
}

void DraftFile::close() {
    if (mapped) {
#ifdef _WIN32
        UnmapViewOfFile(mapped);
#else
        munmap(mapped, mapped_size);
#endif
        mapped = nullptr;
        mapped_size = 0;
    }
}

const DraftEntry* DraftFile::find(const std::string& name) const {
    auto it = by_name.find(name);
    return (it == by_name.end()) ? nullptr : &entries[it->second];
}

} // namespace fermion
