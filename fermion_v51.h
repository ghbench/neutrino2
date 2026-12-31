#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// Engine-agnostic C/C++ library for FERMV510 / Neutrino-2 weights.
// Designed so both standalone CPU runners and custom GPU/ggml backends
// can call the same dequantization, vec_dot, and R3 rotation primitives.

namespace fermion {

struct TensorEntry {
    std::string key0;
    std::string key1;
    std::string kind;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    std::vector<int64_t> shape;
    // Optional metadata for vocab_v51 / side_v51
    int bits = 0;
    int gsize = 0;
    int n_q4 = 0, n_q3 = 0, n_tail = 0, tail_r = 0, vb_start = 0, nv = 0, cols = 0;
    int q4_g = 128, q3_g = 128;
    std::string mode;
    std::string dtype;
};

struct VocabIndex {
    const uint8_t* base = nullptr;
    TensorEntry meta;
    std::vector<uint32_t> rank_in_tier; // prefix rank within q4/q3/tail for token < vb_start
    uint64_t off_q4 = 0, off_q3 = 0, off_tail = 0, off_vb = 0;
};

struct WeightsFile {
    uint8_t* mapped = nullptr;
    size_t mapped_size = 0;
    std::string format;
    std::vector<TensorEntry> entries;
    std::unordered_map<std::string, size_t> by_name; // "key0|key1" -> index

    // Expanded 65536 x 4 FP32 codebooks
    std::vector<float> exp_cb;
    std::vector<float> vocab_cb;

    VocabIndex embed_idx;
    VocabIndex head_idx;

    bool open(const std::string& path);
    void close();
    ~WeightsFile() { close(); }

    const TensorEntry* find(const std::string& k0, const std::string& k1) const;
    const uint8_t* ptr(const TensorEntry* e) const { return e ? (mapped + e->offset) : nullptr; }
};

// Scalar conversions
float fp16_to_fp32(uint16_t h);
float bf16_to_fp32(uint16_t b);

// Codebook & rotation primitives
uint16_t mix16_bijective(uint16_t x);
void expand_hyb_l16_table(const int8_t* lut_i8_1024x4, float sigma, std::vector<float>& out_65536x4);
void r3_signs(int li, const std::string& name, int cols, std::vector<float>& out_signs);
void rot_ortho_q(int li, const std::string& name, int k, std::vector<float>& out_q);
void sylvester_hadamard_vec(float* x, int n, int block_size = 16);
void r3_apply_vec(float* x, int li, const std::string& name, int cols, bool inv = false, int block_size = 256);

struct DraftEntry {
    std::string name;
    std::string scheme;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    int bits = 4;
    int gsize = 128;
    std::vector<int64_t> shape;
};

struct DraftFile {
    uint8_t* mapped = nullptr;
    size_t mapped_size = 0;
    std::vector<DraftEntry> entries;
    std::unordered_map<std::string, size_t> by_name;
    bool open(const std::string& path);
    void close();
    ~DraftFile() { close(); }
    const DraftEntry* find(const std::string& name) const;
    const uint8_t* ptr(const DraftEntry* e) const { return e ? (mapped + e->offset) : nullptr; }
};

// ggml-compatible row dequantizers & dot products (CPU)
void unpack_trellis_tb(const uint8_t* packed, int r, int T, int L, uint16_t* out_states);
void unpack_nbits_lsb(const uint8_t* packed, int n, int bits, uint8_t* out);

void dequant_nf_row(const uint8_t* q_row, const uint16_t* sc_row, int cols, int bits, int gsize, float* out);
float vec_dot_nf_row(const uint8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int bits, int gsize);

void dequant_q8_g64(const int8_t* q, const uint16_t* sc, int n, int gsize, float* out);
float vec_dot_q8_g64_row(const int8_t* q_row, const uint16_t* sc_row, const float* x, int cols, int gsize);

// Unpack a single hyb_l16_tb tile (18*r bytes -> 576 FP32 weights) or dot-product with x[576]
void dequant_hyb_l16_tile(const uint8_t* tile_packed, int r, const float* cb_tbl, const uint16_t* alpha_576, float* out_576);
float vec_dot_hyb_l16_tile(const uint8_t* tile_packed, int r, const float* cb_tbl, const uint16_t* alpha_576, const float* x_576);

// Decode a single token row (C=2304) from vocab_v51
void vocab_decode_row(const VocabIndex& v, int token_id, const float* vocab_cb, float* out_c);

} // namespace fermion
