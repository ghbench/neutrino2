#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
#include <string>
#include <zlib.h>
#include <nlohmann/json.hpp>

static inline uint16_t mix16_bijective(uint16_t x) {
    x = static_cast<uint16_t>((x ^ (x >> 8)) * 0x88b5u);
    x = static_cast<uint16_t>((x ^ (x >> 7)) * 0xdb2du);
    return static_cast<uint16_t>(x ^ (x >> 9));
}

static inline float fp16_to_fp32(uint16_t h) {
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
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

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

static void unpack_nbits_lsb(const uint8_t* packed, int n, int bits, std::vector<uint8_t>& out) {
    out.resize(n);
    const uint32_t mask = (1u << bits) - 1u;
    for (int i = 0; i < n; ++i) {
        int bit_off = i * bits;
        int byte_off = bit_off >> 3;
        int shift = bit_off & 7;
        uint32_t v = packed[byte_off] | (static_cast<uint32_t>(packed[byte_off + 1]) << 8);
        out[i] = static_cast<uint8_t>((v >> shift) & mask);
    }
}

static void unpack_trellis_tb(const uint8_t* packed, int r, int T, int L, std::vector<uint16_t>& states) {
    const int total_bits = T * r;
    auto get_bit = [&](int bit_idx) -> uint32_t {
        int b = (bit_idx % total_bits + total_bits) % total_bits;
        return (packed[b >> 3] >> (7 - (b & 7))) & 1u;
    };
    states.resize(T);
    for (int t = 0; t < T; ++t) {
        uint16_t s = 0;
        int start = t * r - (L - r);
        for (int k = 0; k < L; ++k) {
            s = static_cast<uint16_t>((s << 1) | get_bit(start + k));
        }
        states[t] = s;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "Usage: %s <neutrino-2-server.weights>\n", argv[0]); return 1; }
    std::ifstream ifs(argv[1], std::ios::binary);
    if (!ifs) { std::perror("open"); return 1; }

    constexpr size_t HEADER_W = 272736;
    std::vector<uint8_t> hdr(HEADER_W);
    ifs.read(reinterpret_cast<char*>(hdr.data()), HEADER_W);
    if (std::memcmp(hdr.data(), "FERMV510", 8) != 0) {
        std::fprintf(stderr, "Invalid magic\n"); return 1;
    }

    z_stream zs{};
    zs.next_in = hdr.data() + 44;
    zs.avail_in = static_cast<uInt>(HEADER_W - 44);
    if (inflateInit(&zs) != Z_OK) { std::fprintf(stderr, "inflateInit failed\n"); return 1; }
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
    std::printf("Parsed %s: entries=%zu total_bytes=%llu\n",
        j["format"].get<std::string>().c_str(), j["entries"].size(), j["total_bytes"].get<unsigned long long>());

    uint64_t off = HEADER_W, lut_off = 0, vlut_off = 0, pr4_off = 0, alpha_off = 0;
    uint64_t lut_len = 0, vlut_len = 0, pr4_len = 0, alpha_len = 0;
    uint64_t qproj_q_off = 0, qproj_sc_off = 0, qproj_q_len = 0, qproj_sc_len = 0;
    uint64_t gate0_off = 0, gate0_len = 0, embed_off = 0, embed_len = 0;
    for (auto& e : j["entries"]) {
        uint64_t nb = e[1].get<uint64_t>();
        auto& k = e[0];
        if (k[0] == "lut" && k[1] == "exp_lut_i8") { lut_off = off; lut_len = nb; }
        if (k[0] == "lut" && k[1] == "vocab_lut_i8") { vlut_off = off; vlut_len = nb; }
        if (k[0] == "embed" && k[1] == "vocab_v51") { embed_off = off; embed_len = nb; }
        if (k[0] == "L00" && k[1] == "dn::p_r4") { pr4_off = off; pr4_len = nb; }
        if (k[0] == "L00" && k[1] == "dn::alpha") { alpha_off = off; alpha_len = nb; }
        if (k[0] == "L0.self_attn.q_proj.linear" && k[1] == "q") { qproj_q_off = off; qproj_q_len = nb; }
        if (k[0] == "L0.self_attn.q_proj.linear" && k[1] == "sc") { qproj_sc_off = off; qproj_sc_len = nb; }
        if (k[0] == "side" && k[1] == "layers.0.mlp.gate.weight") { gate0_off = off; gate0_len = nb; }
        off += nb;
    }

    std::vector<int8_t> exp_lut(lut_len);
    ifs.seekg(lut_off); ifs.read(reinterpret_cast<char*>(exp_lut.data()), lut_len);

    std::vector<float> cb_tbl(65536 * 4);
    for (int s = 0; s < 65536; ++s) {
        uint16_t m = mix16_bijective(static_cast<uint16_t>(s));
        int idx = m & 1023;
        int shift = (m >> 14) & 3;
        int signs = (m >> 10) & 15;
        for (int c = 0; c < 4; ++c) {
            float v = static_cast<float>(exp_lut[idx * 4 + ((c + shift) & 3)]) / 36.0f;
            cb_tbl[s * 4 + c] = (signs & (1 << c)) ? -v : v;
        }
    }
    std::printf("cb_tbl[0]=[%.6f, %.6f, %.6f, %.6f]\n", cb_tbl[0], cb_tbl[1], cb_tbl[2], cb_tbl[3]);
    std::printf("cb_tbl[1]=[%.6f, %.6f, %.6f, %.6f]\n", cb_tbl[4], cb_tbl[5], cb_tbl[6], cb_tbl[7]);

    std::vector<uint8_t> tile0(72);
    ifs.seekg(pr4_off); ifs.read(reinterpret_cast<char*>(tile0.data()), 72);
    std::vector<uint16_t> states;
    unpack_trellis_tb(tile0.data(), 4, 144, 16, states);

    std::vector<uint16_t> alpha0(4);
    ifs.seekg(alpha_off); ifs.read(reinterpret_cast<char*>(alpha0.data()), 8);
    float a0 = fp16_to_fp32(alpha0[0]);
    std::printf("L00 dn::p_r4 tile0 states[:4]=[%u, %u, %u, %u] alpha[0]=%.6f\n",
        states[0], states[1], states[2], states[3], a0);
    std::printf("Unpacked weights[:4]=[%.6f, %.6f, %.6f, %.6f]\n",
        cb_tbl[states[0]*4+0]*a0, cb_tbl[states[0]*4+1]*a0, cb_tbl[states[0]*4+2]*a0, cb_tbl[states[0]*4+3]*a0);

    // Dequantize first 4 weights of L0.self_attn.q_proj.linear (NF4, gsize=128)
    std::vector<uint8_t> qp_q(4, 0);
    uint16_t qp_sc0 = 0;
    ifs.seekg(qproj_q_off); ifs.read(reinterpret_cast<char*>(qp_q.data()), 4);
    ifs.seekg(qproj_sc_off); ifs.read(reinterpret_cast<char*>(&qp_sc0), 2);
    std::vector<uint8_t> qp_idx;
    unpack_nbits_lsb(qp_q.data(), 4, 4, qp_idx);
    float qsc0 = fp16_to_fp32(qp_sc0);
    std::printf("L0.q_proj NF4 row0[:4]=[%.6f, %.6f, %.6f, %.6f] (sc=%.6f)\n",
        NF4_C[qp_idx[0]]*qsc0, NF4_C[qp_idx[1]]*qsc0, NF4_C[qp_idx[2]]*qsc0, NF4_C[qp_idx[3]]*qsc0, qsc0);

    // Dequantize first 4 weights of side/layers.0.mlp.gate.weight (q8_g64: int8[294912] + fp16[4608])
    std::vector<int8_t> g_q(4);
    uint16_t g_sc0 = 0;
    ifs.seekg(gate0_off); ifs.read(reinterpret_cast<char*>(g_q.data()), 4);
    ifs.seekg(gate0_off + 294912); ifs.read(reinterpret_cast<char*>(&g_sc0), 2);
    float gsc0 = fp16_to_fp32(g_sc0);
    std::printf("side.L0.mlp.gate q8_g64[:4]=[%.6f, %.6f, %.6f, %.6f] (sc=%.6f)\n",
        g_q[0]*gsc0, g_q[1]*gsc0, g_q[2]*gsc0, g_q[3]*gsc0, gsc0);

    // Verify vocab_v51 embed row 0 (tier lookup) and row 200000 (BF16)
    std::vector<uint8_t> tier_bits(50000);
    ifs.seekg(embed_off); ifs.read(reinterpret_cast<char*>(tier_bits.data()), 50000);
    int tier0 = tier_bits[0] & 3;
    uint64_t vb_off = embed_off + 50000 + 19464192 + 29491200 + 76329088;
    std::vector<uint16_t> vb_row0(4);
    ifs.seekg(vb_off); ifs.read(reinterpret_cast<char*>(vb_row0.data()), 8);
    std::printf("embed tok0 tier=%d | tok200000 bf16[:4]=[%.6f, %.6f, %.6f, %.6f]\n",
        tier0, bf16_to_fp32(vb_row0[0]), bf16_to_fp32(vb_row0[1]), bf16_to_fp32(vb_row0[2]), bf16_to_fp32(vb_row0[3]));

    // Verify CRC32 R3 sign seed
    const char* s0 = "0:q_proj";
    uint32_t seed0 = static_cast<uint32_t>(crc32(0, reinterpret_cast<const Bytef*>(s0), std::strlen(s0)));
    std::mt19937 rng(seed0);
    std::printf("R3 seed('%s')=0x%08x first_4_signs=[%d, %d, %d, %d]\n",
        s0, seed0, (rng() < 0x80000000u)?1:-1, (rng() < 0x80000000u)?1:-1, (rng() < 0x80000000u)?1:-1, (rng() < 0x80000000u)?1:-1);
    return 0;
}
