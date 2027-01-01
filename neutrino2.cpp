#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <direct.h>
#endif

#include "fermion_v51.h"
#include "bpe_tokenizer.h"
#include "cuda_dyn.h"
#include "neutrino2_cuda_kernels.cuh"
#include "neutrino2_ptx.h"
#include "neutrino2_cpu_kernels.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <nlohmann/json.hpp>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// Unified standalone inference engine for Neutrino-2 (FERMV510 + FERMSPC1).
// Uses CUDA GPU by default (embedded AOT PTX + dynamic CUDA Driver API, zero external
// CUDA/NVRTC DLL deps) with automatic fallback to OpenMP/AVX2 CPU kernels (or forced via --cpu).

namespace {

constexpr int HIDDEN = n2_cpu::HIDDEN;
constexpr int N_LAYERS = n2_cpu::N_LAYERS;
constexpr int N_HEADS = n2_cpu::N_HEADS;
constexpr int N_KV_HEADS = n2_cpu::N_KV_HEADS;
constexpr int HEAD_DIM = n2_cpu::HEAD_DIM;
constexpr int KV_DIM = n2_cpu::KV_DIM;
constexpr int Q_DIM = n2_cpu::Q_DIM;
constexpr int N_EXPERTS = n2_cpu::N_EXPERTS;
constexpr int TOP_K = n2_cpu::TOP_K;
constexpr int INTER_DIM = n2_cpu::INTER_DIM;
constexpr int VOCAB_SIZE = n2_cpu::VOCAB_SIZE;
constexpr int SLIDING_WINDOW = n2_cpu::SLIDING_WINDOW;
constexpr int ATTN_RES_BLOCK = n2_cpu::ATTN_RES_BLOCK;
constexpr int DRAFT_LAYERS = n2_cpu::DRAFT_LAYERS;
constexpr int DRAFT_INTER = n2_cpu::DRAFT_INTER;
constexpr int DRAFT_MAX_STEPS = n2_cpu::DRAFT_MAX_STEPS;
constexpr int DRAFT_WIN[DRAFT_LAYERS] = {1024, 8192, 1024};

inline bool is_boundary_layer(int li) { return n2_cpu::is_boundary_layer(li); }
inline bool is_local_layer(int li) { return n2_cpu::is_local_layer(li); }
inline bool is_local_cache_pass(int p) { return n2_cpu::is_local_cache_pass(p); }
inline int choose_prefill_splits(int kv_span, int B, int max_split) {
    if (max_split <= 1 || B < 16 || kv_span <= 8192) return 1;
    int n_splits = (kv_span > 32768) ? 8 : 4;
    if (n_splits > max_split) n_splits = max_split;
    while (n_splits > 1 && (kv_span / n_splits) < 2048) n_splits /= 2;
    return std::max(1, n_splits);
}

struct BlockPtrsHost {
    uint64_t p[10];
};

struct GpuR3 {
    cuda_dyn::CUdeviceptr signs = 0;
    cuda_dyn::CUdeviceptr Q = 0;
    int cols = 0, bs = 0;
};

struct GpuMoeLayer {
    cuda_dyn::CUdeviceptr pr_arr = 0; // uint64_t[9]
    cuda_dyn::CUdeviceptr rates = 0;
    cuda_dyn::CUdeviceptr rank = 0;   // int32[128]
    cuda_dyn::CUdeviceptr alpha = 0;
};

struct GpuModel {
    std::unordered_map<std::string, cuda_dyn::CUdeviceptr> tens;
    cuda_dyn::CUdeviceptr exp_cb = 0, vocab_cb = 0;
    cuda_dyn::CUdeviceptr head_base = 0, head_rank = 0;
    std::unordered_map<std::string, GpuR3> r3;
    GpuMoeLayer moe_gu[N_LAYERS], moe_dn[N_LAYERS];

    cuda_dyn::CUdeviceptr get(const std::string& k0, const std::string& k1) const {
        auto it = tens.find(k0 + "|" + k1);
        return (it == tens.end()) ? 0 : it->second;
    }

    bool add_r3(cuda_dyn::CudaCtx& cu, int li, const std::string& name, int cols, int bs) {
        std::string key = std::to_string(li) + ":" + name;
        if (r3.count(key)) return true;
        std::vector<float> sg;
        fermion::r3_signs(li, name, cols, sg);
        GpuR3 g;
        g.cols = cols; g.bs = bs;
        if (!cu.try_upload(g.signs, sg.data(), sg.size() * sizeof(float))) return false;
        int k = cols / bs;
        if (k > 1) {
            std::vector<float> qv;
            fermion::rot_ortho_q(li, name, k, qv);
            if (!cu.try_upload(g.Q, qv.data(), qv.size() * sizeof(float))) return false;
        }
        r3[key] = g;
        return true;
    }

    bool init(cuda_dyn::CudaCtx& cu, const fermion::WeightsFile& wf) {
        const auto* e_lut = wf.find("lut", "exp_lut_i8");
        const auto* v_lut = wf.find("lut", "vocab_lut_i8");
        if (!e_lut || !v_lut) return false;
        if (!cu.try_upload(exp_cb, wf.ptr(e_lut), e_lut->nbytes)) return false;
        if (!cu.try_upload(vocab_cb, wf.ptr(v_lut), v_lut->nbytes)) return false;
        if (!add_r3(cu, 0, "v51_head", HIDDEN, 256)) return false;
        for (int li = 0; li < N_LAYERS; ++li) {
            if (!add_r3(cu, li, "attn_in", HIDDEN, 256)) return false;
            if (!add_r3(cu, li, "o_in", Q_DIM, 1024)) return false;
            if (!add_r3(cu, li, "gu", HIDDEN, 256)) return false;
            if (!add_r3(cu, li, "dn", INTER_DIM, 128)) return false;
        }

        // Pack model tensors into ~128 MiB aligned VRAM slabs to avoid ~1200 WDDM per-alloc overhead
        const size_t SLAB_CAP = 128ull * 1048576;
        auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
        std::vector<const fermion::TensorEntry*> to_load;
        to_load.reserve(wf.entries.size());
        for (const auto& te : wf.entries) {
            if (te.key0 == "embed" && te.key1 == "vocab_v51") continue; // kept on CPU mmap!
            if (te.key0 == "lut") continue;
            to_load.push_back(&te);
        }
        size_t idx = 0;
        std::vector<uint8_t> staging;
        while (idx < to_load.size()) {
            size_t end = idx;
            size_t slab_bytes = 0;
            while (end < to_load.size()) {
                size_t sz = align256(static_cast<size_t>(to_load[end]->nbytes));
                if (end > idx && slab_bytes + sz > SLAB_CAP) break;
                slab_bytes += sz;
                ++end;
                if (sz >= SLAB_CAP) break;
            }
            cuda_dyn::CUdeviceptr slab = 0;
            if (!cu.try_alloc(slab, slab_bytes, false)) return false;
            staging.resize(slab_bytes);
            size_t off = 0;
            for (size_t j = idx; j < end; ++j) {
                const auto* te = to_load[j];
                std::memcpy(staging.data() + off, wf.mapped + te->offset, static_cast<size_t>(te->nbytes));
                tens[te->key0 + "|" + te->key1] = slab + off;
                off += align256(static_cast<size_t>(te->nbytes));
            }
            cuda_dyn::CUresult rc = cu.api.cuMemcpyHtoDAsync(slab, staging.data(), slab_bytes, cu.stream);
            if (rc != cuda_dyn::CUDA_SUCCESS) return false;
            rc = cu.api.cuStreamSynchronize(cu.stream);
            if (rc != cuda_dyn::CUDA_SUCCESS) return false;
            idx = end;
        }

        head_base = get("head", "vocab_v51");
        if (!cu.try_upload(head_rank, wf.head_idx.rank_in_tier.data(), wf.head_idx.rank_in_tier.size() * sizeof(uint32_t))) return false;

        for (int li = 0; li < N_LAYERS; ++li) {
            char lbuf[8]; std::snprintf(lbuf, sizeof(lbuf), "L%02d", li);
            std::string lstr(lbuf);
            const int8_t* gr = reinterpret_cast<const int8_t*>(wf.ptr(wf.find(lstr, "gu::rates")));
            const int8_t* dr = reinterpret_cast<const int8_t*>(wf.ptr(wf.find(lstr, "dn::rates")));
            int gcnt[9] = {}, dcnt[9] = {};
            int grk[N_EXPERTS], drk[N_EXPERTS];
            for (int e = 0; e < N_EXPERTS; ++e) {
                grk[e] = gcnt[gr[e]]++;
                drk[e] = dcnt[dr[e]]++;
            }
            uint64_t g_ptrs[9] = {}, d_ptrs[9] = {};
            for (int r = 4; r <= 8; ++r) {
                g_ptrs[r] = get(lstr, "gu::p_r" + std::to_string(r));
                d_ptrs[r] = get(lstr, "dn::p_r" + std::to_string(r));
            }
            if (!cu.try_upload(moe_gu[li].pr_arr, g_ptrs, sizeof(g_ptrs))) return false;
            moe_gu[li].rates = get(lstr, "gu::rates");
            if (!cu.try_upload(moe_gu[li].rank, grk, sizeof(grk))) return false;
            moe_gu[li].alpha = get(lstr, "gu::alpha");

            if (!cu.try_upload(moe_dn[li].pr_arr, d_ptrs, sizeof(d_ptrs))) return false;
            moe_dn[li].rates = get(lstr, "dn::rates");
            if (!cu.try_upload(moe_dn[li].rank, drk, sizeof(drk))) return false;
            moe_dn[li].alpha = get(lstr, "dn::alpha");
        }
        return true;
    }
};

struct GpuState {
    int max_seq = 2048;
    int max_batch = 32;
    int kv_mode = 0; // 0=fp16, 1=q4 (n2kv4), 2=q8
    cuda_dyn::CUdeviceptr k_cache[48] = {}, v_cache[48] = {};
    cuda_dyn::CUdeviceptr k_scale[48] = {}, v_scale[48] = {};
    cuda_dyn::CUdeviceptr conv_k = 0, conv_v = 0, conv_pa = 0, conv_pm = 0;
    size_t kv_bytes_per_pass_local = static_cast<size_t>(SLIDING_WINDOW) * KV_DIM * sizeof(uint16_t);
    size_t conv_kv_sz = 48ull * KV_DIM * 4 * sizeof(float);
    size_t conv_h_sz = 48ull * HIDDEN * 4 * sizeof(float);

    // Reusable scratch buffers
    cuda_dyn::CUdeviceptr d_h = 0, d_h05 = 0, d_prev_loop = 0, d_h_entry = 0;
    cuda_dyn::CUdeviceptr d_blocks[8] = {};
    cuda_dyn::CUdeviceptr d_att_q = 0, d_att_k = 0, d_att_v = 0;
    cuda_dyn::CUdeviceptr d_prev_q = 0, d_prev_k = 0, d_prev_v = 0, d_prev_m = 0;
    cuda_dyn::CUdeviceptr d_q_src = 0, d_k_src = 0, d_v_src = 0;
    cuda_dyn::CUdeviceptr d_hq = 0, d_hk = 0, d_hv = 0;
    cuda_dyn::CUdeviceptr d_hq_r = 0, d_hk_r = 0, d_hv_r = 0;
    cuda_dyn::CUdeviceptr d_q = 0, d_k = 0, d_v = 0, d_rpb = 0, d_attn_out = 0, d_ogate = 0, d_oproj = 0;
    cuda_dyn::CUdeviceptr d_attn_pm = 0, d_attn_pl = 0, d_attn_po = 0, d_w_fp16 = 0, d_moe_i8 = 0;
    int max_prefill_split = 0;
    bool use_mma = false;
    bool use_dp4a = false;
    cuda_dyn::CUdeviceptr d_dyn_w = 0, d_msg_cat = 0, d_msg_z = 0, d_msg_fg = 0, d_msg_mg = 0;
    cuda_dyn::CUdeviceptr d_mlp_in = 0, d_mlp_src = 0, d_mlp = 0, d_gate_log = 0, d_y_moe = 0;
    cuda_dyn::CUdeviceptr d_exp_ids = 0, d_exp_w = 0, d_bcnt = 0, d_boff = 0, d_bt = 0, d_bki = 0, d_act = 0;
    cuda_dyn::CUdeviceptr d_x_moe = 0, d_x_moe_q8 = 0, d_x_moe_sc = 0, d_hmid = 0, d_hmid_q8 = 0, d_hmid_sc = 0, d_exp_outs = 0;
    static constexpr int MAX_GPU_PEN = 512;
    static constexpr int MAX_GPU_CAND = 1024;
    cuda_dyn::CUdeviceptr d_fin_in = 0, d_h_rots = 0, d_logits = 0, d_pmax = 0, d_pid = 0, d_best = 0, d_pos0 = 0;
    cuda_dyn::CUdeviceptr d_samp_cfg = 0, d_pen_ids = 0, d_pen_add = 0, d_pen_rep = 0;
    cuda_dyn::CUdeviceptr d_cand_cnt = 0, d_cand_ids = 0, d_cand_w = 0, d_total_sum = 0, d_best_prob = 0;
    cuda_dyn::CUdeviceptr d_n_pen_b = 0, d_pen_ids_b = 0, d_pen_add_b = 0, d_pen_rep_b = 0;
    cuda_dyn::CUdeviceptr d_cand_cnt_b = 0, d_cand_ids_b = 0, d_cand_w_b = 0, d_total_sum_b = 0, d_best_prob_b = 0;

    // Conv snapshots on GPU for up to 9 verify tokens
    cuda_dyn::CUdeviceptr d_snaps_k = 0, d_snaps_v = 0, d_snaps_pa = 0, d_snaps_pm = 0;
    size_t snap_kv_stride = 48ull * KV_DIM * 4;
    size_t snap_h_stride = 48ull * HIDDEN * 4;

    bool init(cuda_dyn::CudaCtx& cu, int mseq, int mbatch, bool with_draft, int use_kv_mode = 0) {
        max_seq = mseq; max_batch = mbatch; kv_mode = use_kv_mode;
        size_t kv_tot = 0, sc_tot = 0;
        size_t kv_off[48], sc_off[48];
        for (int p = 0; p < 48; ++p) {
            int cap = is_local_cache_pass(p) ? SLIDING_WINDOW : max_seq;
            kv_off[p] = kv_tot;
            sc_off[p] = sc_tot;
            if (kv_mode == 1) {
                kv_tot += static_cast<size_t>(cap) * (KV_DIM / 2);
                sc_tot += static_cast<size_t>(cap) * N_KV_HEADS * 4 * sizeof(uint16_t);
            } else if (kv_mode == 2) {
                kv_tot += static_cast<size_t>(cap) * KV_DIM;
                sc_tot += static_cast<size_t>(cap) * N_KV_HEADS * 4 * sizeof(uint16_t);
            } else {
                kv_tot += static_cast<size_t>(cap) * KV_DIM * sizeof(uint16_t);
            }
        }
        cuda_dyn::CUdeviceptr k_slab = 0, v_slab = 0, ks_slab = 0, vs_slab = 0;
        if (!cu.try_alloc(k_slab, kv_tot, true)) return false;
        if (!cu.try_alloc(v_slab, kv_tot, true)) return false;
        if (kv_mode > 0) {
            if (!cu.try_alloc(ks_slab, sc_tot, true)) return false;
            if (!cu.try_alloc(vs_slab, sc_tot, true)) return false;
        }
        for (int p = 0; p < 48; ++p) {
            k_cache[p] = k_slab + kv_off[p];
            v_cache[p] = v_slab + kv_off[p];
            if (kv_mode > 0) {
                k_scale[p] = ks_slab + sc_off[p];
                v_scale[p] = vs_slab + sc_off[p];
            }
        }
        if (!cu.try_alloc(conv_k, conv_kv_sz, true)) return false;
        if (!cu.try_alloc(conv_v, conv_kv_sz, true)) return false;
        if (!cu.try_alloc(conv_pa, conv_h_sz, true)) return false;
        if (!cu.try_alloc(conv_pm, conv_h_sz, true)) return false;

        size_t BH = static_cast<size_t>(mbatch) * HIDDEN * sizeof(float);
        size_t BQ = static_cast<size_t>(mbatch) * Q_DIM * sizeof(float);
        size_t BKV = static_cast<size_t>(mbatch) * KV_DIM * sizeof(float);
        if (!cu.try_alloc(d_h, BH) || !cu.try_alloc(d_h05, BH) || !cu.try_alloc(d_prev_loop, BH) || !cu.try_alloc(d_h_entry, BH)) return false;
        for (int b = 0; b < 8; ++b) if (!cu.try_alloc(d_blocks[b], BH)) return false;
        if (!cu.try_alloc(d_att_q, BH) || !cu.try_alloc(d_att_k, BH) || !cu.try_alloc(d_att_v, BH)) return false;
        if (!cu.try_alloc(d_prev_q, BH) || !cu.try_alloc(d_prev_k, BH) || !cu.try_alloc(d_prev_v, BH) || !cu.try_alloc(d_prev_m, BH)) return false;
        if (!cu.try_alloc(d_q_src, BH) || !cu.try_alloc(d_k_src, BH) || !cu.try_alloc(d_v_src, BH)) return false;
        if (!cu.try_alloc(d_hq, BH) || !cu.try_alloc(d_hk, BH) || !cu.try_alloc(d_hv, BH)) return false;
        if (!cu.try_alloc(d_hq_r, BH) || !cu.try_alloc(d_hk_r, BH) || !cu.try_alloc(d_hv_r, BH)) return false;
        if (!cu.try_alloc(d_q, BQ) || !cu.try_alloc(d_k, BKV) || !cu.try_alloc(d_v, BKV)) return false;
        if (!cu.try_alloc(d_rpb, static_cast<size_t>(mbatch) * N_HEADS * 16 * sizeof(float))) return false;
        if (!cu.try_alloc(d_attn_out, BQ) || !cu.try_alloc(d_ogate, BQ) || !cu.try_alloc(d_oproj, BH)) return false;
        use_mma = (cu.cc_major >= 8 || (cu.cc_major == 7 && cu.cc_minor >= 5));
        use_dp4a = (!use_mma && (cu.cc_major > 6 || (cu.cc_major == 6 && cu.cc_minor >= 1)));
        static constexpr int MAX_PREFILL_SPLIT = 8;
        max_prefill_split = (use_mma && max_seq > 8192) ? MAX_PREFILL_SPLIT : 0;
        size_t po_rows = 9ull * 32ull;
        if (max_prefill_split > 0) {
            po_rows = std::max(po_rows, static_cast<size_t>(mbatch) * static_cast<size_t>(max_prefill_split));
        }
        if (!cu.try_alloc(d_attn_pm, po_rows * N_HEADS * sizeof(float))) return false;
        if (!cu.try_alloc(d_attn_pl, po_rows * N_HEADS * sizeof(float))) return false;
        if (!cu.try_alloc(d_attn_po, po_rows * N_HEADS * 128 * sizeof(float))) return false;
        if (use_mma) {
            if (!cu.try_alloc(d_w_fp16, 3072ull * 3072ull * sizeof(uint16_t))) return false;
            if (!cu.try_alloc(d_moe_i8, 16ull * 2304ull * 2304ull)) return false;
        }
        if (!cu.try_alloc(d_dyn_w, static_cast<size_t>(mbatch) * 32 * sizeof(float))) return false;
        if (!cu.try_alloc(d_msg_cat, BH * 2)) return false;
        if (!cu.try_alloc(d_msg_z, static_cast<size_t>(mbatch) * 64 * sizeof(float))) return false;
        if (!cu.try_alloc(d_msg_fg, BH) || !cu.try_alloc(d_msg_mg, BH)) return false;
        if (!cu.try_alloc(d_mlp_in, BH) || !cu.try_alloc(d_mlp_src, BH) || !cu.try_alloc(d_mlp, BH)) return false;
        if (!cu.try_alloc(d_gate_log, static_cast<size_t>(mbatch) * N_EXPERTS * sizeof(float))) return false;
        if (!cu.try_alloc(d_y_moe, BH)) return false;
        if (!cu.try_alloc(d_exp_ids, static_cast<size_t>(mbatch) * TOP_K * sizeof(int))) return false;
        if (!cu.try_alloc(d_exp_w, static_cast<size_t>(mbatch) * TOP_K * sizeof(float))) return false;
        if (!cu.try_alloc(d_bcnt, N_EXPERTS * sizeof(int))) return false;
        if (!cu.try_alloc(d_boff, N_EXPERTS * sizeof(int))) return false;
        if (!cu.try_alloc(d_bt, static_cast<size_t>(mbatch) * TOP_K * sizeof(int))) return false;
        if (!cu.try_alloc(d_bki, static_cast<size_t>(mbatch) * TOP_K * sizeof(int))) return false;
        if (!cu.try_alloc(d_act, N_EXPERTS * sizeof(int))) return false;
        if (!cu.try_alloc(d_x_moe, BH)) return false;
        if (!cu.try_alloc(d_x_moe_q8, static_cast<size_t>(mbatch) * (HIDDEN / 4) * sizeof(int))) return false;
        if (!cu.try_alloc(d_x_moe_sc, static_cast<size_t>(mbatch) * sizeof(float))) return false;
        if (!cu.try_alloc(d_hmid, static_cast<size_t>(mbatch) * TOP_K * INTER_DIM * sizeof(float))) return false;
        if (!cu.try_alloc(d_hmid_q8, static_cast<size_t>(mbatch) * TOP_K * (INTER_DIM / 4) * sizeof(int))) return false;
        if (!cu.try_alloc(d_hmid_sc, static_cast<size_t>(mbatch) * TOP_K * sizeof(float))) return false;
        if (!cu.try_alloc(d_exp_outs, static_cast<size_t>(mbatch) * TOP_K * HIDDEN * sizeof(float))) return false;
        if (!cu.try_alloc(d_fin_in, BH)) return false;

        int max_v = with_draft ? 9 : 1;
        if (!cu.try_alloc(d_h_rots, static_cast<size_t>(max_v) * HIDDEN * sizeof(float))) return false;
        if (!cu.try_alloc(d_logits, static_cast<size_t>(max_v) * VOCAB_SIZE * sizeof(float))) return false;
        if (!cu.try_alloc(d_pmax, static_cast<size_t>(max_v) * 256 * sizeof(float))) return false;
        if (!cu.try_alloc(d_pid, static_cast<size_t>(max_v) * 256 * sizeof(int))) return false;
        if (!cu.try_alloc(d_best, static_cast<size_t>(max_v) * sizeof(int))) return false;
        if (!cu.try_alloc(d_pos0, sizeof(int))) return false;
        if (!cu.try_alloc(d_samp_cfg, 32)) return false;
        if (!cu.try_alloc(d_pen_ids, MAX_GPU_PEN * sizeof(int))) return false;
        if (!cu.try_alloc(d_pen_add, MAX_GPU_PEN * sizeof(float))) return false;
        if (!cu.try_alloc(d_pen_rep, MAX_GPU_PEN)) return false;
        if (!cu.try_alloc(d_cand_cnt, sizeof(int))) return false;
        if (!cu.try_alloc(d_cand_ids, MAX_GPU_CAND * sizeof(int))) return false;
        if (!cu.try_alloc(d_cand_w, MAX_GPU_CAND * sizeof(float))) return false;
        if (!cu.try_alloc(d_total_sum, sizeof(float))) return false;
        if (!cu.try_alloc(d_best_prob, sizeof(float))) return false;
        if (!cu.try_alloc(d_n_pen_b, static_cast<size_t>(max_v) * sizeof(int))) return false;
        if (!cu.try_alloc(d_pen_ids_b, static_cast<size_t>(max_v) * MAX_GPU_PEN * sizeof(int))) return false;
        if (!cu.try_alloc(d_pen_add_b, static_cast<size_t>(max_v) * MAX_GPU_PEN * sizeof(float))) return false;
        if (!cu.try_alloc(d_pen_rep_b, static_cast<size_t>(max_v) * MAX_GPU_PEN)) return false;
        if (!cu.try_alloc(d_cand_cnt_b, static_cast<size_t>(max_v) * sizeof(int))) return false;
        if (!cu.try_alloc(d_cand_ids_b, static_cast<size_t>(max_v) * MAX_GPU_CAND * sizeof(int))) return false;
        if (!cu.try_alloc(d_cand_w_b, static_cast<size_t>(max_v) * MAX_GPU_CAND * sizeof(float))) return false;
        if (!cu.try_alloc(d_total_sum_b, static_cast<size_t>(max_v) * sizeof(float))) return false;
        if (!cu.try_alloc(d_best_prob_b, static_cast<size_t>(max_v) * sizeof(float))) return false;

        if (with_draft) {
            if (!cu.try_alloc(d_snaps_k, 9 * conv_kv_sz)) return false;
            if (!cu.try_alloc(d_snaps_v, 9 * conv_kv_sz)) return false;
            if (!cu.try_alloc(d_snaps_pa, 9 * conv_h_sz)) return false;
            if (!cu.try_alloc(d_snaps_pm, 9 * conv_h_sz)) return false;
        }
        return true;
    }

    void init_snaps(cuda_dyn::CudaCtx& cu, int M) {
        for (int i = 0; i < M; ++i) {
            cu.d2d_async(d_snaps_k + i * conv_kv_sz, conv_k, conv_kv_sz);
            cu.d2d_async(d_snaps_v + i * conv_kv_sz, conv_v, conv_kv_sz);
            cu.d2d_async(d_snaps_pa + i * conv_h_sz, conv_pa, conv_h_sz);
            cu.d2d_async(d_snaps_pm + i * conv_h_sz, conv_pm, conv_h_sz);
        }
    }

    void restore_snap(cuda_dyn::CudaCtx& cu, int idx) {
        cu.d2d_async(conv_k, d_snaps_k + idx * conv_kv_sz, conv_kv_sz);
        cu.d2d_async(conv_v, d_snaps_v + idx * conv_kv_sz, conv_kv_sz);
        cu.d2d_async(conv_pa, d_snaps_pa + idx * conv_h_sz, conv_h_sz);
        cu.d2d_async(conv_pm, d_snaps_pm + idx * conv_h_sz, conv_h_sz);
    }

    void reset(cuda_dyn::CudaCtx& cu) {
        cu.zero_async(conv_k, conv_kv_sz);
        cu.zero_async(conv_v, conv_kv_sz);
        cu.zero_async(conv_pa, conv_h_sz);
        cu.zero_async(conv_pm, conv_h_sz);
        cu.sync();
    }
};

struct GpuDraft {
    std::unordered_map<std::string, cuda_dyn::CUdeviceptr> tens;
    cuda_dyn::CUdeviceptr ck[DRAFT_LAYERS] = {}, cv[DRAFT_LAYERS] = {}, valid[DRAFT_LAYERS] = {};
    cuda_dyn::CUdeviceptr last_tap = 0, a_prev = 0;
    cuda_dyn::CUdeviceptr d_emb = 0, d_x = 0, d_tmp = 0, d_h = 0, d_q = 0, d_k = 0, d_v = 0;
    cuda_dyn::CUdeviceptr d_attn = 0, d_o = 0, d_gate = 0, d_up = 0, d_dout = 0;
    cuda_dyn::CUdeviceptr d_mixed = 0, d_ctx_k = 0, d_ctx_v = 0;
    cuda_dyn::CUdeviceptr d_pos = 0;
    cuda_dyn::CUgraphExec draft_greedy_execs[DRAFT_MAX_STEPS] = {};
    cuda_dyn::CUgraphExec draft_prob_execs[DRAFT_MAX_STEPS] = {};
    cuda_dyn::CUgraphExec draft_samp_execs[DRAFT_MAX_STEPS] = {};

    void destroy_graphs(cuda_dyn::CudaCtx& cu) {
        if (!cu.api.cuGraphExecDestroy) return;
        for (int s = 0; s < DRAFT_MAX_STEPS; ++s) {
            if (draft_greedy_execs[s]) { cu.api.cuGraphExecDestroy(draft_greedy_execs[s]); draft_greedy_execs[s] = nullptr; }
            if (draft_prob_execs[s]) { cu.api.cuGraphExecDestroy(draft_prob_execs[s]); draft_prob_execs[s] = nullptr; }
            if (draft_samp_execs[s]) { cu.api.cuGraphExecDestroy(draft_samp_execs[s]); draft_samp_execs[s] = nullptr; }
        }
    }

    cuda_dyn::CUdeviceptr get(const std::string& n) const {
        auto it = tens.find(n);
        return (it == tens.end()) ? 0 : it->second;
    }

    bool init(cuda_dyn::CudaCtx& cu, const fermion::DraftFile& df, int max_batch) {
        for (const auto& de : df.entries) {
            cuda_dyn::CUdeviceptr p = 0;
            if (!cu.try_upload(p, df.mapped + de.offset, de.nbytes)) return false;
            tens[de.name] = p;
        }
        for (int li = 0; li < DRAFT_LAYERS; ++li) {
            int cap = DRAFT_WIN[li] + DRAFT_MAX_STEPS;
            size_t kvb = static_cast<size_t>(cap) * KV_DIM * sizeof(uint16_t);
            if (!cu.try_alloc(ck[li], kvb, true)) return false;
            if (!cu.try_alloc(cv[li], kvb, true)) return false;
            if (!cu.try_alloc(valid[li], DRAFT_WIN[li], true)) return false;
        }
        if (!cu.try_alloc(last_tap, 4ull * HIDDEN * sizeof(float), true)) return false;
        if (!cu.try_alloc(a_prev, HIDDEN * sizeof(float), true)) return false;
        if (!cu.try_alloc(d_emb, HIDDEN * sizeof(float)) || !cu.try_alloc(d_x, HIDDEN * sizeof(float))) return false;
        if (!cu.try_alloc(d_tmp, HIDDEN * sizeof(float)) || !cu.try_alloc(d_h, HIDDEN * sizeof(float))) return false;
        if (!cu.try_alloc(d_q, Q_DIM * sizeof(float)) || !cu.try_alloc(d_k, KV_DIM * sizeof(float)) || !cu.try_alloc(d_v, KV_DIM * sizeof(float))) return false;
        if (!cu.try_alloc(d_attn, Q_DIM * sizeof(float)) || !cu.try_alloc(d_o, HIDDEN * sizeof(float))) return false;
        if (!cu.try_alloc(d_gate, DRAFT_INTER * sizeof(float)) || !cu.try_alloc(d_up, DRAFT_INTER * sizeof(float)) || !cu.try_alloc(d_dout, HIDDEN * sizeof(float))) return false;
        if (!cu.try_alloc(d_mixed, static_cast<size_t>(max_batch) * HIDDEN * sizeof(float))) return false;
        if (!cu.try_alloc(d_ctx_k, static_cast<size_t>(max_batch) * KV_DIM * sizeof(float))) return false;
        if (!cu.try_alloc(d_ctx_v, static_cast<size_t>(max_batch) * KV_DIM * sizeof(float))) return false;
        if (!cu.try_alloc(d_pos, sizeof(int))) return false;
        return true;
    }

    void reset(cuda_dyn::CudaCtx& cu) {
        for (int li = 0; li < DRAFT_LAYERS; ++li) {
            cu.zero_async(valid[li], DRAFT_WIN[li]);
        }
        cu.zero_async(last_tap, 4ull * HIDDEN * sizeof(float));
        cu.zero_async(a_prev, HIDDEN * sizeof(float));
        cu.sync();
    }

    void append_ctx_batch(cuda_dyn::CudaCtx& cu, cuda_dyn::CUdeviceptr d_taps_Bx4xH, int pos0, int B) {
        if (B <= 0) return;
        auto tn0 = get("tap_norms.0.weight"), tn1 = get("tap_norms.1.weight");
        auto tn2 = get("tap_norms.2.weight"), tn3 = get("tap_norms.3.weight");
        auto fuse = get("fuse_ch_weight");
        for (int li = 0; li < DRAFT_LAYERS; ++li) {
            std::string lp = "layers." + std::to_string(li) + ".";
            auto dfl = get(lp + "dflare_norm.weight");
            auto kcn = get(lp + "self_attn.k_norm_ctx.weight");
            auto kc_w = get(lp + "self_attn.k_proj_ctx.weight");
            auto vc_w = get(lp + "self_attn.v_proj_ctx.weight");
            int row = li + 1;
            void* a_mix[] = { &d_taps_Bx4xH, &tn0, &tn1, &tn2, &tn3, &fuse, &row, &dfl, &d_mixed };
            cu.launch("k_draft_mix", B, 1, 1, 256, 1, 1, 0, a_mix);

            int rows = KV_DIM, cols = HIDDEN, bits = 4, gs = 128;
            cuda_dyn::CUdeviceptr kc_sc = kc_w + static_cast<size_t>(rows) * cols / 2;
            cuda_dyn::CUdeviceptr vc_sc = vc_w + static_cast<size_t>(rows) * cols / 2;
            bool fast8 = (bits == 4 && gs == 128 && (cols & 255) == 0) ||
                         (bits == 5 && gs == 128 && (cols & 127) == 0 && cols <= 3072);
            unsigned gx = (rows + 7) / 8;
            unsigned gy = fast8 ? ((B == 1) ? 1u : static_cast<unsigned>((B + 7) / 8)) : static_cast<unsigned>((B + 3) / 4);
            void* ak[] = { &kc_w, &kc_sc, &d_mixed, &d_ctx_k, &rows, &cols, &B, &bits, &gs };
            cu.launch("k_matvec_nf", gx, gy, 1, 256, 1, 1, 0, ak);
            void* av[] = { &vc_w, &vc_sc, &d_mixed, &d_ctx_v, &rows, &cols, &B, &bits, &gs };
            cu.launch("k_matvec_nf", gx, gy, 1, 256, 1, 1, 0, av);

            int nkv = N_KV_HEADS, hd = HEAD_DIM;
            void* akn[] = { &d_ctx_k, &kcn, &nkv, &hd };
            cu.launch("k_rmsnorm_heads_bf16", N_KV_HEADS, B, 1, 128, 1, 1, 0, akn);
            cuda_dyn::CUdeviceptr null_pos = 0;
            void* akr[] = { &d_ctx_k, &nkv, &pos0, &null_pos };
            cu.launch("k_draft_rope", N_KV_HEADS, B, 1, 64, 1, 1, 0, akr);

            int win = DRAFT_WIN[li];
            void* ast[] = { &d_ctx_k, &d_ctx_v, &ck[li], &cv[li], &valid[li], &pos0, &win };
            cu.launch("k_draft_store_ctx_fp16", 4, B, 1, 256, 1, 1, 0, ast);
        }
        cu.d2d_async(last_tap, d_taps_Bx4xH + static_cast<size_t>(B - 1) * 4 * HIDDEN * sizeof(float), 4ull * HIDDEN * sizeof(float));
    }
};

void launch_nf(cuda_dyn::CudaCtx& cu, const GpuModel& gm, const std::string& prefix,
               cuda_dyn::CUdeviceptr X, int B, int rows, int cols, cuda_dyn::CUdeviceptr out, const fermion::WeightsFile& wf,
               const GpuState* st_opt = nullptr) {
    auto dq = gm.get(prefix, "q");
    auto dsc = gm.get(prefix, "sc");
    const auto* te_q = wf.find(prefix, "q");
    if (!dq || !dsc || !te_q) {
        cu.zero_async(out, static_cast<size_t>(B) * rows * sizeof(float));
        return;
    }
    int bits = 4;
    int gs = te_q->gsize > 0 ? te_q->gsize : 128;
    if (te_q->nbytes == static_cast<uint64_t>(rows) * cols * 3 / 8) bits = 3;
    else if (te_q->nbytes == static_cast<uint64_t>(rows) * cols * 5 / 8) bits = 5;
    if (st_opt && st_opt->use_mma && B >= 16 && (cols & 31) == 0 && (cols & 7) == 0 &&
        static_cast<size_t>(rows) * cols <= 3072ull * 3072ull) {
        cuda_dyn::CUdeviceptr wf16 = st_opt->d_w_fp16;
        void* adq[] = { &dq, &dsc, &wf16, &rows, &cols, &bits, &gs };
        cu.launch("k_dequant_nf_to_fp16", static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>((rows + 7) / 8), 1, 256, 1, 1, 0, adq);
        void* agm[] = { &wf16, &X, &out, &rows, &cols, &B };
        cu.launch("k_gemm_fp16_mma", static_cast<unsigned>((rows + 63) / 64), static_cast<unsigned>((B + 63) / 64), 1, 128, 1, 1, 0, agm);
        return;
    }
    bool fast8 = (bits == 4 && gs == 128 && (cols & 255) == 0) ||
                 (bits == 5 && gs == 128 && (cols & 127) == 0 && cols <= 3072);
    unsigned gx = (rows + 7) / 8;
    if (B >= 16 && bits == 4 && gs == 128 && (cols & 255) == 0) {
        if (st_opt && !st_opt->use_mma && B >= 32 && (rows & 3) == 0) {
            unsigned gym = static_cast<unsigned>((B + 63) / 64);
            void* args[] = { &dq, &dsc, &X, &out, &rows, &cols, &B };
            if (rows <= 1024) {
                unsigned gxm = static_cast<unsigned>((rows + 63) / 64);
                cu.launch("k_gemm_nf4_rb64x64", gxm, gym, 1, 128, 1, 1, 0, args);
            } else {
                unsigned gxm = static_cast<unsigned>((rows + 127) / 128);
                cu.launch("k_gemm_nf4_rb128x64", gxm, gym, 1, 128, 1, 1, 0, args);
            }
            return;
        }
        unsigned gy = static_cast<unsigned>((B + 31) / 32);
        void* args[] = { &dq, &dsc, &X, &out, &rows, &cols, &B };
        cu.launch("k_gemm_nf4_t32", gx, gy, 1, 256, 1, 1, 0, args);
        return;
    }
    unsigned gy = fast8 ? ((B == 1) ? 1u : static_cast<unsigned>((B + 7) / 8)) : static_cast<unsigned>((B + 3) / 4);
    void* args[] = { &dq, &dsc, &X, &out, &rows, &cols, &B, &bits, &gs };
    cu.launch("k_matvec_nf", gx, gy, 1, 256, 1, 1, 0, args);
}

void launch_q8(cuda_dyn::CudaCtx& cu, const GpuModel& gm, const std::string& k0, const std::string& k1,
               int rows, int cols, cuda_dyn::CUdeviceptr X, int B, cuda_dyn::CUdeviceptr out,
               const GpuState* st_opt = nullptr) {
    auto dp = gm.get(k0, k1);
    if (!dp) {
        cu.zero_async(out, static_cast<size_t>(B) * rows * sizeof(float));
        return;
    }
    if (st_opt && st_opt->use_mma && B >= 16 && (cols & 63) == 0 &&
        static_cast<size_t>(rows) * cols <= 3072ull * 3072ull) {
        cuda_dyn::CUdeviceptr wf16 = st_opt->d_w_fp16;
        void* adq[] = { &dp, &wf16, &rows, &cols };
        cu.launch("k_dequant_q8_to_fp16", static_cast<unsigned>((cols + 127) / 128), static_cast<unsigned>((rows + 7) / 8), 1, 256, 1, 1, 0, adq);
        void* agm[] = { &wf16, &X, &out, &rows, &cols, &B };
        cu.launch("k_gemm_fp16_mma", static_cast<unsigned>((rows + 63) / 64), static_cast<unsigned>((B + 63) / 64), 1, 128, 1, 1, 0, agm);
        return;
    }
    if (st_opt && st_opt->use_dp4a && B >= 16 && (cols & 63) == 0) {
        unsigned gy = static_cast<unsigned>((B + 31) / 32);
        void* args[] = { &dp, &X, &out, &rows, &cols, &B };
        if (cols == 64) {
            cu.launch("k_gemm_q8_c64_dp4a", static_cast<unsigned>((rows + 127) / 128), gy, 1, 256, 1, 1, 0, args);
        } else {
            cu.launch("k_gemm_q8_t32_dp4a", static_cast<unsigned>((rows + 15) / 16), gy, 1, 256, 1, 1, 0, args);
        }
        return;
    }
    unsigned gx = (rows + 7) / 8;
    if (B >= 16 && (cols & 127) == 0) {
        unsigned gy = static_cast<unsigned>((B + 31) / 32);
        void* args[] = { &dp, &X, &out, &rows, &cols, &B };
        cu.launch("k_gemm_q8_t32", gx, gy, 1, 256, 1, 1, 0, args);
        return;
    }
    unsigned gy = (B + 3) / 4;
    void* args[] = { &dp, &X, &out, &rows, &cols, &B };
    cu.launch("k_matvec_q8_g64", gx, gy, 1, 256, 1, 1, 0, args);
}

void launch_block_attn_res(cuda_dyn::CudaCtx& cu, const std::vector<cuda_dyn::CUdeviceptr>& blocks,
                           cuda_dyn::CUdeviceptr cur, int B, cuda_dyn::CUdeviceptr query_f32, cuda_dyn::CUdeviceptr out) {
    BlockPtrsHost bp{};
    int nb = static_cast<int>(blocks.size());
    for (int i = 0; i < nb && i < 10; ++i) bp.p[i] = blocks[i];
    int cols = HIDDEN;
    void* args[] = { &bp, &nb, &cur, &query_f32, &out, &cols };
    cu.launch("k_block_attn_res", B, 1, 1, 256, 1, 1, 0, args);
}

void launch_block_attn_res_3(cuda_dyn::CudaCtx& cu, const std::vector<cuda_dyn::CUdeviceptr>& blocks,
                             cuda_dyn::CUdeviceptr cur, int B,
                             cuda_dyn::CUdeviceptr q0, cuda_dyn::CUdeviceptr q1, cuda_dyn::CUdeviceptr q2,
                             cuda_dyn::CUdeviceptr o0, cuda_dyn::CUdeviceptr o1, cuda_dyn::CUdeviceptr o2) {
    BlockPtrsHost bp{};
    int nb = static_cast<int>(blocks.size());
    for (int i = 0; i < nb && i < 10; ++i) bp.p[i] = blocks[i];
    int cols = HIDDEN;
    void* args[] = { &bp, &nb, &cur, &q0, &q1, &q2, &o0, &o1, &o2, &cols };
    cu.launch("k_block_attn_res_3", B, 1, 1, 256, 1, 1, 0, args);
}

void launch_msg_gate(cuda_dyn::CudaCtx& cu, const GpuModel& gm, const std::string& prefix,
                     cuda_dyn::CUdeviceptr cur, cuda_dyn::CUdeviceptr prev, int B,
                     GpuState& st, cuda_dyn::CUdeviceptr out) {
    if (!gm.get("side", prefix + ".down_proj.weight")) {
        cu.d2d_async(out, cur, static_cast<size_t>(B) * HIDDEN * sizeof(float));
        return;
    }
    int cols = HIDDEN;
    void* ap[] = { &cur, &prev, &st.d_msg_cat, &cols };
    cu.launch("k_msg_gate_prep_cat", B, 1, 1, 256, 1, 1, 0, ap);
    launch_q8(cu, gm, "side", prefix + ".down_proj.weight", 64, 4608, st.d_msg_cat, B, st.d_msg_z, &st);
    auto w_fg = gm.get("side", prefix + ".forget_gate_proj.weight");
    auto w_mg = gm.get("side", prefix + ".message_gate_proj.weight");
    if (B <= 16 && w_fg && w_mg) {
        void* af[] = { &w_fg, &w_mg, &st.d_msg_z, &cur, &prev, &out, &cols };
        cu.launch("k_msg_gate_fg_mg_apply_q8_c64", static_cast<unsigned>((HIDDEN + 7) / 8), static_cast<unsigned>(B), 1, 256, 1, 1, 0, af);
        return;
    }
    launch_q8(cu, gm, "side", prefix + ".forget_gate_proj.weight", HIDDEN, 64, st.d_msg_z, B, st.d_msg_fg, &st);
    launch_q8(cu, gm, "side", prefix + ".message_gate_proj.weight", HIDDEN, 64, st.d_msg_z, B, st.d_msg_mg, &st);
    int n = B * HIDDEN;
    void* aa[] = { &cur, &prev, &st.d_msg_fg, &st.d_msg_mg, &out, &n };
    cu.launch("k_msg_gate_apply", (n + 255) / 256, 1, 1, 256, 1, 1, 0, aa);
}

void launch_r3(cuda_dyn::CudaCtx& cu, const GpuModel& gm, int li, const std::string& name,
               cuda_dyn::CUdeviceptr in_x, cuda_dyn::CUdeviceptr out_x, int B, int inv = 0) {
    const auto& r = gm.r3.at(std::to_string(li) + ":" + name);
    auto rs = r.signs, rq = r.Q;
    int cols = r.cols, bs = r.bs, sn = 0;
    unsigned bdim = (!inv && (cols / bs) == 9 && (bs == 256 || bs == 128)) ? 288u :
                    ((!inv && (cols / bs) == 3 && bs == 1024) ? 384u : 256u);
    void* args[] = { &in_x, &out_x, &rs, &rq, &cols, &bs, &inv, &sn };
    cu.launch("k_r3_apply", B, 1, 1, bdim, 1, 1, 0, args);
}

void launch_r3_3(cuda_dyn::CudaCtx& cu, const GpuModel& gm, int li, const std::string& name,
                 cuda_dyn::CUdeviceptr in0, cuda_dyn::CUdeviceptr in1, cuda_dyn::CUdeviceptr in2,
                 cuda_dyn::CUdeviceptr out0, cuda_dyn::CUdeviceptr out1, cuda_dyn::CUdeviceptr out2, int B) {
    const auto& r = gm.r3.at(std::to_string(li) + ":" + name);
    auto rs = r.signs, rq = r.Q;
    int cols = r.cols, bs = r.bs;
    unsigned bdim = ((cols / bs) == 9 && (bs == 256 || bs == 128)) ? 288u : 256u;
    void* args[] = { &in0, &in1, &in2, &out0, &out1, &out2, &rs, &rq, &cols, &bs, &B };
    cu.launch("k_r3_apply3", 3 * B, 1, 1, bdim, 1, 1, 0, args);
}

void launch_r3_q8(cuda_dyn::CudaCtx& cu, const GpuModel& gm, int li, const std::string& name,
                  cuda_dyn::CUdeviceptr in_x, cuda_dyn::CUdeviceptr tmp_f32,
                  cuda_dyn::CUdeviceptr out_q8, cuda_dyn::CUdeviceptr out_sc, int B) {
    const auto& r = gm.r3.at(std::to_string(li) + ":" + name);
    auto rs = r.signs, rq = r.Q;
    int cols = r.cols, bs = r.bs;
    unsigned bdim = ((cols / bs) == 9 && (bs == 256 || bs == 128)) ? 288u : 256u;
    void* args[] = { &in_x, &tmp_f32, &out_q8, &out_sc, &rs, &rq, &cols, &bs };
    cu.launch("k_r3_apply_q8", B, 1, 1, bdim, 1, 1, 0, args);
}

struct ProfAcc {
    double prep = 0, qkv = 0, attn = 0, oproj = 0, gate = 0, gu = 0, dn = 0, rest = 0;
};

void run_layer_pass_gpu(
    cuda_dyn::CudaCtx& cu, const fermion::WeightsFile& wf, const GpuModel& gm, GpuState& st,
    int pass_idx, int li, int pos0, int B,
    std::vector<cuda_dyn::CUdeviceptr>& blocks, cuda_dyn::CUdeviceptr prev_loop_out, bool save_snaps,
    ProfAcc* prof = nullptr
) {
    auto ck = [&](double& acc, auto& tp) {
        if (!prof) return;
        cu.sync();
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - tp).count();
        tp = now;
    };
    if (prof) cu.sync();
    auto tp = std::chrono::steady_clock::now();
    std::string ldot = "L" + std::to_string(li) + ".";
    std::string sl = "layers." + std::to_string(li) + ".";
    const bool boundary = is_boundary_layer(li);
    if (boundary) cu.d2d_async(st.d_h_entry, st.d_h, static_cast<size_t>(B) * HIDDEN * sizeof(float));

    const auto* att_q_te = wf.find("side", sl + "attention_input.query");
    auto att_q = gm.get("side", sl + "attention_input.query");
    cuda_dyn::CUdeviceptr aq_ptr = st.d_att_q, ak_ptr = st.d_att_k, av_ptr = st.d_att_v;
    if (att_q && att_q_te && att_q_te->nbytes >= static_cast<uint64_t>(3 * HIDDEN * sizeof(float))) {
        cuda_dyn::CUdeviceptr q0 = att_q;
        cuda_dyn::CUdeviceptr q1 = att_q + HIDDEN * sizeof(float);
        cuda_dyn::CUdeviceptr q2 = att_q + 2ull * HIDDEN * sizeof(float);
        launch_block_attn_res_3(cu, blocks, st.d_h, B, q0, q1, q2, st.d_att_q, st.d_att_k, st.d_att_v);
    } else {
        launch_block_attn_res(cu, blocks, st.d_h, B, att_q, st.d_att_q);
        ak_ptr = st.d_att_q;
        av_ptr = st.d_att_q;
    }

    bool has_msg = (li >= 6 && li < 18 && prev_loop_out != 0 && gm.get("side", "message_input.query") != 0);
    cuda_dyn::CUdeviceptr q_src = aq_ptr, k_src = ak_ptr, v_src = av_ptr;
    if (has_msg) {
        int m_idx = li - 6;
        auto mq = gm.get("side", "message_input.query");
        std::vector<cuda_dyn::CUdeviceptr> mblocks;
        if (blocks.size() > 2) mblocks.assign(blocks.begin() + 2, blocks.end());
        auto mq0 = mq + (m_idx * 4 + 0) * HIDDEN * sizeof(float);
        auto mq1 = mq + (m_idx * 4 + 1) * HIDDEN * sizeof(float);
        auto mq2 = mq + (m_idx * 4 + 2) * HIDDEN * sizeof(float);
        auto mq3 = mq + (m_idx * 4 + 3) * HIDDEN * sizeof(float);
        launch_block_attn_res_3(cu, mblocks, prev_loop_out, B, mq0, mq1, mq2, st.d_prev_q, st.d_prev_k, st.d_prev_v);
        launch_block_attn_res(cu, mblocks, prev_loop_out, B, mq3, st.d_prev_m);
        launch_msg_gate(cu, gm, sl + "q_message_gate", aq_ptr, st.d_prev_q, B, st, st.d_q_src);
        launch_msg_gate(cu, gm, sl + "k_message_gate", ak_ptr, st.d_prev_k, B, st, st.d_k_src);
        launch_msg_gate(cu, gm, sl + "v_message_gate", av_ptr, st.d_prev_v, B, st, st.d_v_src);
        q_src = st.d_q_src; k_src = st.d_k_src; v_src = st.d_v_src;
    }

    auto in_nw = gm.get("side", sl + "input_layernorm.weight");
    auto q_nw = gm.get("side", sl + "q_input_layernorm.weight"); if (!q_nw) q_nw = in_nw;
    auto k_nw = gm.get("side", sl + "k_input_layernorm.weight"); if (!k_nw) k_nw = in_nw;
    auto v_nw = gm.get("side", sl + "v_input_layernorm.weight"); if (!v_nw) v_nw = in_nw;
    int hcols = HIDDEN, ng0 = 0;
    void* n3[] = { &q_src, &k_src, &v_src, &q_nw, &k_nw, &v_nw, &st.d_hq, &st.d_hk, &st.d_hv, &hcols, &B };
    cu.launch("k_rmsnorm_bf16_3", 3 * B, 1, 1, 256, 1, 1, 0, n3);

    launch_r3_3(cu, gm, li, "attn_in", st.d_hq, st.d_hk, st.d_hv, st.d_hq_r, st.d_hk_r, st.d_hv_r, B);
    ck(prof->prep, tp);

    auto nf_bits_g128 = [&](const std::string& pfx, int rows, int cols) -> int {
        auto dq = gm.get(pfx, "q");
        auto dsc = gm.get(pfx, "sc");
        const auto* te_q = wf.find(pfx, "q");
        if (!dq || !dsc || !te_q) return 0;
        int gs = te_q->gsize > 0 ? te_q->gsize : 128;
        if (gs != 128) return 0;
        if (te_q->nbytes == static_cast<uint64_t>(rows) * cols / 2) return 4;
        if (te_q->nbytes == static_cast<uint64_t>(rows) * cols * 5 / 8) return 5;
        return 0;
    };
    const std::string q_pfx = ldot + "self_attn.q_proj.linear";
    const std::string k_pfx = ldot + "self_attn.k_proj.linear";
    const std::string v_pfx = ldot + "self_attn.v_proj.linear";
    const std::string rpb_pfx = ldot + "self_attn.relative_position_bias.linear";
    const std::string og_pfx = ldot + "self_attn.o_proj.gate_proj";
    bool fused_qro = (B == 1 &&
        nf_bits_g128(q_pfx, Q_DIM, HIDDEN) == 4 &&
        nf_bits_g128(rpb_pfx, N_HEADS * 16, HIDDEN) == 4 &&
        nf_bits_g128(og_pfx, Q_DIM, HIDDEN) == 4);
    int kb1 = (B == 1) ? nf_bits_g128(k_pfx, KV_DIM, HIDDEN) : 0;
    int vb1 = (B == 1) ? nf_bits_g128(v_pfx, KV_DIM, HIDDEN) : 0;
    bool fused_kv = (B == 1 && (kb1 == 4 || kb1 == 5) && (vb1 == 4 || vb1 == 5));
    if (fused_qro) {
        auto dq0 = gm.get(q_pfx, "q"), dsc0 = gm.get(q_pfx, "sc");
        auto dq1 = gm.get(rpb_pfx, "q"), dsc1 = gm.get(rpb_pfx, "sc");
        auto dq2 = gm.get(og_pfx, "q"), dsc2 = gm.get(og_pfx, "sc");
        int r0 = Q_DIM, r1 = N_HEADS * 16, r2 = Q_DIM;
        void* am3[] = { &dq0, &dsc0, &st.d_q, &r0, &dq1, &dsc1, &st.d_rpb, &r1, &dq2, &dsc2, &st.d_ogate, &r2, &st.d_hq_r, &hcols };
        cu.launch("k_matvec_nf4_multi3_b1", static_cast<unsigned>((r0 + r1 + r2) / 8), 1, 1, 256, 1, 1, 0, am3);
    } else {
        launch_nf(cu, gm, wf.ptr(wf.find(q_pfx, "q")) ? q_pfx : "", st.d_hq_r, B, Q_DIM, HIDDEN, st.d_q, wf, &st);
    }
    if (fused_kv) {
        auto dk = gm.get(k_pfx, "q"), dks = gm.get(k_pfx, "sc");
        auto dv = gm.get(v_pfx, "q"), dvs = gm.get(v_pfx, "sc");
        int kv_rows = KV_DIM;
        void* akv2[] = { &dk, &dks, &st.d_hk_r, &st.d_k, &kb1, &dv, &dvs, &st.d_hv_r, &st.d_v, &vb1, &kv_rows, &hcols };
        cu.launch("k_matvec_nf_pair_b1", static_cast<unsigned>(KV_DIM / 8), 2, 1, 256, 1, 1, 0, akv2);
    } else {
        launch_nf(cu, gm, k_pfx, st.d_hk_r, B, KV_DIM, HIDDEN, st.d_k, wf, &st);
        launch_nf(cu, gm, v_pfx, st.d_hv_r, B, KV_DIM, HIDDEN, st.d_v, wf, &st);
    }
    ck(prof->qkv, tp);

    if (auto qnw = gm.get("side", sl + "self_attn.q_proj.norm.scale")) {
        int qd = Q_DIM;
        void* am[] = { &st.d_q, &qnw, &qd, &B };
        cu.launch("k_mul_bf16", (B * Q_DIM + 255) / 256, 1, 1, 256, 1, 1, 0, am);
    }

    uint64_t snap_off_kv = static_cast<uint64_t>(pass_idx) * KV_DIM * 4;
    auto ring_k = st.conv_k + snap_off_kv * sizeof(float);
    auto ring_v = st.conv_v + snap_off_kv * sizeof(float);
    cuda_dyn::CUdeviceptr d_sk = save_snaps ? st.d_snaps_k : 0;
    cuda_dyn::CUdeviceptr d_sv = save_snaps ? st.d_snaps_v : 0;
    int kv_dim = KV_DIM;

    if (auto kw = gm.get("side", sl + "self_attn.k_proj.sconv.conv1d.weight")) {
        void* ac[] = { &ring_k, &kw, &st.d_k, &kv_dim, &B, &d_sk, &st.snap_kv_stride, &snap_off_kv };
        cu.launch("k_sconv_static", KV_DIM / 256, 1, 1, 256, 1, 1, 0, ac);
    } else if (auto ksw = gm.get("side", sl + "self_attn.k_proj.sconv.static_weight")) {
        auto kwp = gm.get("side", sl + "self_attn.k_proj.sconv.weight_proj.weight");
        int d_rows = 32;
        void* amv[] = { &kwp, &st.d_hk, &st.d_dyn_w, &d_rows, &hcols, &B };
        cu.launch("k_matvec_bf16", (32 + 7) / 8, (B + 3) / 4, 1, 256, 1, 1, 0, amv);
        void* adc[] = { &ring_k, &ksw, &st.d_dyn_w, &st.d_k, &kv_dim, &B, &d_sk, &st.snap_kv_stride, &snap_off_kv };
        cu.launch("k_sconv_dyn", KV_DIM / 256, 1, 1, 256, 1, 1, 0, adc);
    }

    if (auto vw = gm.get("side", sl + "self_attn.v_proj.sconv.conv1d.weight")) {
        void* ac[] = { &ring_v, &vw, &st.d_v, &kv_dim, &B, &d_sv, &st.snap_kv_stride, &snap_off_kv };
        cu.launch("k_sconv_static", KV_DIM / 256, 1, 1, 256, 1, 1, 0, ac);
    } else if (auto vsw = gm.get("side", sl + "self_attn.v_proj.sconv.static_weight")) {
        auto vwp = gm.get("side", sl + "self_attn.v_proj.sconv.weight_proj.weight");
        int d_rows = 32;
        void* amv[] = { &vwp, &st.d_hv, &st.d_dyn_w, &d_rows, &hcols, &B };
        cu.launch("k_matvec_bf16", (32 + 7) / 8, (B + 3) / 4, 1, 256, 1, 1, 0, amv);
        void* adc[] = { &ring_v, &vsw, &st.d_dyn_w, &st.d_v, &kv_dim, &B, &d_sv, &st.snap_kv_stride, &snap_off_kv };
        cu.launch("k_sconv_dyn", KV_DIM / 256, 1, 1, 256, 1, 1, 0, adc);
    }

    int nh = N_HEADS, nkv = N_KV_HEADS, loc_l = is_local_layer(li) ? 1 : 0;
    auto dp0 = st.d_pos0;
    void* aqp[] = { &st.d_q, &pos0, &nh, &dp0 };
    cu.launch("k_q_post", N_HEADS, B, 1, 128, 1, 1, 0, aqp);
    if (st.kv_mode == 1) {
        void* akvp[] = { &st.d_k, &st.d_v, &st.k_cache[pass_idx], &st.k_scale[pass_idx], &st.v_cache[pass_idx], &st.v_scale[pass_idx], &pos0, &loc_l, &nkv, &dp0 };
        cu.launch("k_kv_post_store_q4", N_KV_HEADS, B, 1, 128, 1, 1, 0, akvp);
    } else if (st.kv_mode == 2) {
        void* akvp[] = { &st.d_k, &st.d_v, &st.k_cache[pass_idx], &st.k_scale[pass_idx], &st.v_cache[pass_idx], &st.v_scale[pass_idx], &pos0, &loc_l, &nkv, &dp0 };
        cu.launch("k_kv_post_store_q8", N_KV_HEADS, B, 1, 128, 1, 1, 0, akvp);
    } else {
        void* akvp[] = { &st.d_k, &st.d_v, &st.k_cache[pass_idx], &st.v_cache[pass_idx], &pos0, &loc_l, &nkv, &dp0 };
        cu.launch("k_kv_post_store_fp16", N_KV_HEADS, B, 1, 128, 1, 1, 0, akvp);
    }

    if (!fused_qro) {
        launch_nf(cu, gm, rpb_pfx, st.d_hq_r, B, N_HEADS * 16, HIDDEN, st.d_rpb, wf, &st);
    }
    if (auto rn = gm.get("side", sl + "self_attn.relative_position_bias.norm.scale")) {
        int rcols = N_HEADS * 16;
        void* am[] = { &st.d_rpb, &rn, &rcols, &B };
        cu.launch("k_mul_bf16", (B * rcols + 255) / 256, 1, 1, 256, 1, 1, 0, am);
    }
    void* arpb[] = { &st.d_rpb, &pos0, &nh, &dp0 };
    cu.launch("k_rpb_post", N_HEADS, B, 1, 32, 1, 1, 0, arpb);

    auto rp_proj = gm.get("side", sl + "self_attn.relative_position_bias.proj");
    auto sink_w = gm.get("side", sl + "self_attn.sink_proj.weight");
    int p_min_est = loc_l ? std::max(0, pos0 - SLIDING_WINDOW + 1) : 0;
    int kv_span = (pos0 + B - 1) - p_min_est;
    int pf_splits = (st.use_mma && B >= 16) ? choose_prefill_splits(kv_span, B, st.max_prefill_split) : 1;
    if (st.kv_mode == 1) {
        if (st.use_mma && B >= 16) {
            if (pf_splits > 1) {
                void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.k_scale[pass_idx], &st.v_cache[pass_idx], &st.v_scale[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &pos0, &loc_l, &B, &dp0, &pf_splits, &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po };
                cu.launch("k_attn_prefill_mma_split_q4", N_HEADS, static_cast<unsigned>((B + 15) / 16), static_cast<unsigned>(pf_splits), 128, 1, 1, 0, aatt);
                void* ared[] = { &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po, &st.d_attn_out, &pf_splits };
                cu.launch("k_attn_reduce", N_HEADS, B, 1, 128, 1, 1, 0, ared);
            } else {
                void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.k_scale[pass_idx], &st.v_cache[pass_idx], &st.v_scale[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &st.d_attn_out, &pos0, &loc_l, &B, &dp0 };
                cu.launch("k_attn_prefill_mma_q4", N_HEADS, static_cast<unsigned>((B + 15) / 16), 1, 128, 1, 1, 0, aatt);
            }
        } else if (!st.use_mma && B >= 16) {
            void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.k_scale[pass_idx], &st.v_cache[pass_idx], &st.v_scale[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &st.d_attn_out, &pos0, &loc_l, &B, &dp0 };
            cu.launch("k_attn_prefill_f32_q4", N_HEADS, static_cast<unsigned>((B + 31) / 32), 1, 256, 1, 1, 0, aatt);
        } else {
            int split_k = (B <= 9 && st.max_seq > 512) ? ((B == 1) ? (loc_l ? 16 : 32) : (loc_l ? 8 : 16)) : 1;
            void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.k_scale[pass_idx], &st.v_cache[pass_idx], &st.v_scale[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &st.d_attn_out, &pos0, &loc_l, &dp0, &split_k, &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po };
            cu.launch("k_attn_q4", N_KV_HEADS, B, static_cast<unsigned>(split_k), 128, 1, 1, 0, aatt);
            if (split_k > 1) {
                void* ared[] = { &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po, &st.d_attn_out, &split_k };
                cu.launch("k_attn_reduce", N_HEADS, B, 1, 128, 1, 1, 0, ared);
            }
        }
    } else if (st.kv_mode == 2) {
        if (st.use_mma && B >= 16) {
            if (pf_splits > 1) {
                void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.k_scale[pass_idx], &st.v_cache[pass_idx], &st.v_scale[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &pos0, &loc_l, &B, &dp0, &pf_splits, &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po };
                cu.launch("k_attn_prefill_mma_split_q8", N_HEADS, static_cast<unsigned>((B + 15) / 16), static_cast<unsigned>(pf_splits), 128, 1, 1, 0, aatt);
                void* ared[] = { &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po, &st.d_attn_out, &pf_splits };
                cu.launch("k_attn_reduce", N_HEADS, B, 1, 128, 1, 1, 0, ared);
            } else {
                void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.k_scale[pass_idx], &st.v_cache[pass_idx], &st.v_scale[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &st.d_attn_out, &pos0, &loc_l, &B, &dp0 };
                cu.launch("k_attn_prefill_mma_q8", N_HEADS, static_cast<unsigned>((B + 15) / 16), 1, 128, 1, 1, 0, aatt);
            }
        } else if (!st.use_mma && B >= 16) {
            void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.k_scale[pass_idx], &st.v_cache[pass_idx], &st.v_scale[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &st.d_attn_out, &pos0, &loc_l, &B, &dp0 };
            cu.launch("k_attn_prefill_f32_q8", N_HEADS, static_cast<unsigned>((B + 31) / 32), 1, 256, 1, 1, 0, aatt);
        } else {
            int split_k = (B <= 9 && st.max_seq > 512) ? ((B == 1) ? (loc_l ? 16 : 32) : (loc_l ? 8 : 16)) : 1;
            void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.k_scale[pass_idx], &st.v_cache[pass_idx], &st.v_scale[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &st.d_attn_out, &pos0, &loc_l, &dp0, &split_k, &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po };
            cu.launch("k_attn_q8", N_KV_HEADS, B, static_cast<unsigned>(split_k), 128, 1, 1, 0, aatt);
            if (split_k > 1) {
                void* ared[] = { &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po, &st.d_attn_out, &split_k };
                cu.launch("k_attn_reduce", N_HEADS, B, 1, 128, 1, 1, 0, ared);
            }
        }
    } else if (st.use_mma && B >= 16) {
        if (pf_splits > 1) {
            void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.v_cache[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &pos0, &loc_l, &B, &dp0, &pf_splits, &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po };
            cu.launch("k_attn_prefill_mma_split", N_HEADS, static_cast<unsigned>((B + 15) / 16), static_cast<unsigned>(pf_splits), 128, 1, 1, 0, aatt);
            void* ared[] = { &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po, &st.d_attn_out, &pf_splits };
            cu.launch("k_attn_reduce", N_HEADS, B, 1, 128, 1, 1, 0, ared);
        } else {
            void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.v_cache[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &st.d_attn_out, &pos0, &loc_l, &B, &dp0 };
            cu.launch("k_attn_prefill_mma", N_HEADS, static_cast<unsigned>((B + 15) / 16), 1, 128, 1, 1, 0, aatt);
        }
    } else if (!st.use_mma && B >= 16) {
        void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.v_cache[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &st.d_attn_out, &pos0, &loc_l, &B, &dp0 };
        cu.launch("k_attn_prefill_f32_fp16", N_HEADS, static_cast<unsigned>((B + 31) / 32), 1, 256, 1, 1, 0, aatt);
    } else {
        int split_k = (B <= 9 && st.max_seq > 512) ? ((B == 1) ? (loc_l ? 16 : 32) : (loc_l ? 8 : 16)) : 1;
        void* aatt[] = { &st.d_q, &st.k_cache[pass_idx], &st.v_cache[pass_idx], &st.d_rpb, &rp_proj, &sink_w, &st.d_hq, &st.d_attn_out, &pos0, &loc_l, &dp0, &split_k, &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po };
        cu.launch("k_attn_fp16", N_KV_HEADS, B, static_cast<unsigned>(split_k), 128, 1, 1, 0, aatt);
        if (split_k > 1) {
            void* ared[] = { &st.d_attn_pm, &st.d_attn_pl, &st.d_attn_po, &st.d_attn_out, &split_k };
            cu.launch("k_attn_reduce", N_HEADS, B, 1, 128, 1, 1, 0, ared);
        }
    }
    ck(prof->attn, tp);

    if (!fused_qro) {
        launch_nf(cu, gm, og_pfx, st.d_hq_r, B, Q_DIM, HIDDEN, st.d_ogate, wf, &st);
    }
    int bqd = B * Q_DIM;
    void* aog[] = { &st.d_attn_out, &st.d_ogate, &bqd };
    cu.launch("k_ogate_mul", (bqd + 255) / 256, 1, 1, 256, 1, 1, 0, aog);
    launch_r3(cu, gm, li, "o_in", st.d_attn_out, st.d_attn_out, B);
    launch_nf(cu, gm, ldot + "self_attn.o_proj.linear", st.d_attn_out, B, HIDDEN, Q_DIM, st.d_oproj, wf, &st);
    ck(prof->oproj, tp);

    uint64_t snap_off_h = static_cast<uint64_t>(pass_idx) * HIDDEN * 4;
    if (auto paw = gm.get("side", sl + "post_attention_convolution.conv1d.weight")) {
        auto ring_pa = st.conv_pa + snap_off_h * sizeof(float);
        cuda_dyn::CUdeviceptr d_spa = save_snaps ? st.d_snaps_pa : 0;
        void* ac[] = { &ring_pa, &paw, &st.d_oproj, &hcols, &B, &d_spa, &st.snap_h_stride, &snap_off_h };
        cu.launch("k_sconv_static", HIDDEN / 256, 1, 1, 256, 1, 1, 0, ac);
    }

    int bh = B * HIDDEN;
    if (boundary) {
        size_t idx = blocks.size();
        cu.d2d_async(st.d_blocks[idx], st.d_h_entry, static_cast<size_t>(B) * HIDDEN * sizeof(float));
        blocks.push_back(st.d_blocks[idx]);
        cu.d2d_async(st.d_h, st.d_oproj, static_cast<size_t>(B) * HIDDEN * sizeof(float));
    } else {
        void* aadd[] = { &st.d_h, &st.d_oproj, &bh };
        cu.launch("k_add_f32", (bh + 255) / 256, 1, 1, 256, 1, 1, 0, aadd);
    }

    auto mlp_q = gm.get("side", sl + "mlp_input.query");
    launch_block_attn_res(cu, blocks, st.d_h, B, mlp_q, st.d_mlp_in);
    cuda_dyn::CUdeviceptr mlp_src = st.d_mlp_in;
    if (has_msg) {
        launch_msg_gate(cu, gm, sl + "mlp_message_gate", st.d_mlp_in, st.d_prev_m, B, st, st.d_mlp_src);
        mlp_src = st.d_mlp_src;
    }

    auto pa_nw = gm.get("side", sl + "post_attention_layernorm.weight");
    void* nmlp[] = { &mlp_src, &pa_nw, &st.d_mlp, &hcols, &ng0 };
    cu.launch("k_rmsnorm_bf16", B, 1, 1, 256, 1, 1, 0, nmlp);

    launch_q8(cu, gm, "side", sl + "mlp.gate.weight", N_EXPERTS, HIDDEN, st.d_mlp, B, st.d_gate_log, &st);
    cuda_dyn::CUdeviceptr ebias = gm.get("bias", "e_score_correction_bias");
    if (ebias) ebias += static_cast<size_t>(li) * N_EXPERTS * sizeof(float);
    void* atk[] = { &st.d_gate_log, &ebias, &st.d_exp_ids, &st.d_exp_w, &B };
    cu.launch("k_moe_topk", B, 1, 1, 128, 1, 1, 0, atk);
    auto ecb = gm.exp_cb;
    auto mgu = gm.moe_gu[li];
    auto mdn = gm.moe_dn[li];
    if (B == 1) {
        launch_r3_q8(cu, gm, li, "gu", st.d_mlp, st.d_x_moe, st.d_x_moe_q8, st.d_x_moe_sc, 1);
        ck(prof->gate, tp);
        void* agu1[] = { &mgu.pr_arr, &mgu.rates, &mgu.rank, &mgu.alpha, &ecb, &st.d_x_moe_q8, &st.d_x_moe_sc, &st.d_exp_ids, &st.d_hmid };
        cu.launch("k_moe_gu_b1", (INTER_DIM + 31) / 32, TOP_K, 1, 256, 1, 1, 0, agu1);
        ck(prof->gu, tp);

        launch_r3_q8(cu, gm, li, "dn", st.d_hmid, st.d_hmid, st.d_hmid_q8, st.d_hmid_sc, TOP_K);
        void* adn1[] = { &mdn.pr_arr, &mdn.rates, &mdn.rank, &mdn.alpha, &ecb, &st.d_hmid_q8, &st.d_hmid_sc, &st.d_exp_ids, &st.d_exp_outs };
        cu.launch("k_moe_dn_b1", (HIDDEN + 31) / 32, TOP_K, 1, 256, 1, 1, 0, adn1);
        ck(prof->dn, tp);
    } else {
        int max_act = std::min(N_EXPERTS, B * TOP_K);
        void* abk[] = { &st.d_exp_ids, &B, &st.d_bcnt, &st.d_boff, &st.d_bt, &st.d_bki, &st.d_act, &max_act };
        cu.launch("k_moe_bucket", 1, 1, 1, 128, 1, 1, 0, abk);

        launch_r3_q8(cu, gm, li, "gu", st.d_mlp, st.d_x_moe, st.d_x_moe_q8, st.d_x_moe_sc, B);
        ck(prof->gate, tp);
        if (st.use_mma && B >= 64) {
            int max_nt = std::min(16, (B * TOP_K + 31) / 32);
            int rows_gu = 2304, nt_gu = 4;
            for (int e_base = 0; e_base < N_EXPERTS; e_base += 16) {
                void* adq[] = { &mgu.pr_arr, &mgu.rates, &mgu.rank, &ecb, &st.d_bcnt, &e_base, &rows_gu, &nt_gu, &st.d_moe_i8 };
                cu.launch("k_dequant_hyb_batch", 2304 / 8, 16, 4, 256, 1, 1, 0, adq);
                void* agm[] = { &st.d_moe_i8, &mgu.alpha, &st.d_x_moe_q8, &st.d_x_moe_sc, &st.d_bcnt, &st.d_boff, &st.d_bt, &st.d_bki, &e_base, &st.d_hmid };
                cu.launch("k_moe_gu_mma", 18, static_cast<unsigned>(max_nt), 16, 128, 1, 1, 0, agm);
            }
            ck(prof->gu, tp);

            launch_r3_q8(cu, gm, li, "dn", st.d_hmid, st.d_hmid, st.d_hmid_q8, st.d_hmid_sc, B * TOP_K);
            int rows_dn = 2304, nt_dn = 2;
            for (int e_base = 0; e_base < N_EXPERTS; e_base += 16) {
                void* adq[] = { &mdn.pr_arr, &mdn.rates, &mdn.rank, &ecb, &st.d_bcnt, &e_base, &rows_dn, &nt_dn, &st.d_moe_i8 };
                cu.launch("k_dequant_hyb_batch", 2304 / 8, 16, 2, 256, 1, 1, 0, adq);
                void* adm[] = { &st.d_moe_i8, &mdn.alpha, &st.d_hmid_q8, &st.d_hmid_sc, &st.d_bcnt, &st.d_boff, &st.d_bt, &st.d_bki, &e_base, &st.d_exp_outs };
                cu.launch("k_moe_dn_mma", 36, static_cast<unsigned>(max_nt), 16, 128, 1, 1, 0, adm);
            }
            ck(prof->dn, tp);
        } else if (B <= 5) {
            void* agu[] = { &mgu.pr_arr, &mgu.rates, &mgu.rank, &mgu.alpha, &ecb, &st.d_x_moe_q8, &st.d_x_moe_sc, &st.d_act, &st.d_bcnt, &st.d_boff, &st.d_bt, &st.d_bki, &st.d_hmid };
            cu.launch("k_moe_gu_smallb", (INTER_DIM + 31) / 32, max_act, 1, 256, 1, 1, 0, agu);
            ck(prof->gu, tp);

            launch_r3_q8(cu, gm, li, "dn", st.d_hmid, st.d_hmid, st.d_hmid_q8, st.d_hmid_sc, B * TOP_K);
            void* adn[] = { &mdn.pr_arr, &mdn.rates, &mdn.rank, &mdn.alpha, &ecb, &st.d_hmid_q8, &st.d_hmid_sc, &st.d_act, &st.d_bcnt, &st.d_boff, &st.d_bt, &st.d_bki, &st.d_exp_outs };
            cu.launch("k_moe_dn_smallb", (HIDDEN + 31) / 32, max_act, 1, 256, 1, 1, 0, adn);
            ck(prof->dn, tp);
        } else {
            void* agu[] = { &mgu.pr_arr, &mgu.rates, &mgu.rank, &mgu.alpha, &ecb, &st.d_x_moe_q8, &st.d_x_moe_sc, &st.d_act, &st.d_bcnt, &st.d_boff, &st.d_bt, &st.d_bki, &st.d_hmid };
            cu.launch("k_moe_gu_grouped_sm61", INTER_DIM / 8, max_act, 1, 256, 1, 1, 0, agu);
            ck(prof->gu, tp);

            launch_r3_q8(cu, gm, li, "dn", st.d_hmid, st.d_hmid, st.d_hmid_q8, st.d_hmid_sc, B * TOP_K);
            void* adn[] = { &mdn.pr_arr, &mdn.rates, &mdn.rank, &mdn.alpha, &ecb, &st.d_hmid_q8, &st.d_hmid_sc, &st.d_act, &st.d_bcnt, &st.d_boff, &st.d_bt, &st.d_bki, &st.d_exp_outs };
            cu.launch("k_moe_dn_grouped_sm61", HIDDEN / 8, max_act, 1, 256, 1, 1, 0, adn);
            ck(prof->dn, tp);
        }
    }

    void* asc[] = { &st.d_exp_outs, &st.d_exp_w, &st.d_y_moe };
    cu.launch("k_moe_scatter_sum", (HIDDEN + 255) / 256, B, 1, 256, 1, 1, 0, asc);

    if (auto pmw = gm.get("side", sl + "post_mlp_convolution.conv1d.weight")) {
        auto ring_pm = st.conv_pm + snap_off_h * sizeof(float);
        cuda_dyn::CUdeviceptr d_spm = save_snaps ? st.d_snaps_pm : 0;
        void* ac[] = { &ring_pm, &pmw, &st.d_y_moe, &hcols, &B, &d_spm, &st.snap_h_stride, &snap_off_h };
        cu.launch("k_sconv_static", HIDDEN / 256, 1, 1, 256, 1, 1, 0, ac);
    }
    void* aadd[] = { &st.d_h, &st.d_y_moe, &bh };
    cu.launch("k_add_f32", (bh + 255) / 256, 1, 1, 256, 1, 1, 0, aadd);
    ck(prof->rest, tp);
}

struct SampleParams {
    float temp = 0.0f;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;
    float dry_multiplier = 0.0f;
    float dry_base = 1.75f;
    int dry_allowed_length = 2;
    int dry_penalty_last_n = 256;

    bool needs_sampling() const {
        return temp > 0.0f || repeat_penalty != 1.0f || dry_multiplier > 0.0f;
    }
};

static float parse_thinking_effort(const std::string& raw) {
    std::string s = raw;
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "none" || s == "off" || s == "false" || s == "0") return 0.0f;
    if (s == "minimal") return 0.1f;
    if (s == "low") return 0.2f;
    if (s == "medium" || s == "med" || s == "1") return 0.45f;
    if (s == "high" || s == "2") return 0.8f;
    if (s == "xhigh" || s == "max") return 0.95f;
    char* endp = nullptr;
    float v = std::strtof(s.c_str(), &endp);
    if (endp == s.c_str()) return 0.0f;
    return std::max(0.0f, std::min(0.99f, v));
}

static int parse_ctx_len(const std::string& raw) {
    size_t a = 0, b = raw.size();
    while (a < b && std::isspace(static_cast<unsigned char>(raw[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(raw[b - 1]))) --b;
    std::string s = raw.substr(a, b - a);
    if (s.empty()) return 512;
    bool is_k = (s.back() == 'k' || s.back() == 'K');
    if (is_k) s.pop_back();
    double v = std::atof(s.c_str());
    int n = is_k ? static_cast<int>(std::llround(v * 1024.0)) : static_cast<int>(std::llround(v));
    return std::max(256, n);
}

static std::string format_effort_str(float e) {
    if (e <= 0.0f) return "0";
    e = std::min(0.99f, e);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", e);
    std::string s(buf);
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s.empty() ? "0" : s;
}

static int default_thinking_budget(float e) {
    if (e <= 0.0f) return 0;
    if (e <= 0.25f) return 2048;
    if (e <= 0.60f) return 4096;
    return 12288;
}

static bool detect_thinking_loop(const std::vector<int>& hist) {
    const int n = static_cast<int>(hist.size());
    auto match_rep = [&](int L, int reps) -> bool {
        if (n < L * reps) return false;
        const int base = n - L;
        for (int r = 1; r < reps; ++r) {
            const int start = n - (r + 1) * L;
            for (int j = 0; j < L; ++j) {
                if (hist[start + j] != hist[base + j]) return false;
            }
        }
        return true;
    };
    const int max_l3 = std::min(64, n / 3);
    for (int L = 8; L <= max_l3; ++L) {
        if (match_rep(L, 3)) return true;
    }
    const int max_l6 = std::min(7, n / 6);
    for (int L = 2; L <= max_l6; ++L) {
        if (match_rep(L, 6)) return true;
    }
    return false;
}

static void compute_dry_penalties(
    const std::vector<int>& recent, const SampleParams& sp,
    std::unordered_map<int, float>& out_pen
) {
    out_pen.clear();
    if (sp.dry_multiplier <= 0.0f || sp.dry_penalty_last_n <= 0) return;
    const int n = static_cast<int>(recent.size());
    const int allowed = std::max(1, sp.dry_allowed_length);
    if (n < allowed + 1) return;
    const int last_tok = recent[n - 1];
    if (last_tok < 0 || last_tok >= 199998) return;
    const int start = std::max(0, n - sp.dry_penalty_last_n);
    std::unordered_map<int, int> max_lens;
    for (int i = start; i < n - 1; ++i) {
        if (recent[i] != last_tok) continue;
        int L = 1;
        while (i - L >= start && n - 1 - L >= start) {
            int a = recent[i - L];
            int b = recent[n - 1 - L];
            if (a != b || a < 0 || a >= 199998) break;
            ++L;
        }
        if (L >= allowed) {
            int next_t = recent[i + 1];
            if (next_t >= 0 && next_t < 199998) {
                auto it = max_lens.find(next_t);
                if (it == max_lens.end() || L > it->second) max_lens[next_t] = L;
            }
        }
    }
    for (const auto& kv : max_lens) {
        out_pen[kv.first] = sp.dry_multiplier * std::pow(sp.dry_base, static_cast<float>(kv.second - allowed));
    }
}

static int sample_probs_cpu(
    const float* logits, int vocab, const SampleParams& sp, std::mt19937& rng,
    const std::vector<int>* recent_toks,
    std::vector<std::pair<int, float>>* out_dist, float* out_prob, bool want_prob = false
) {
    if (out_dist) out_dist->clear();
    if (!sp.needs_sampling() && !want_prob && !out_dist) {
        float max_l = logits[0];
        int best_id = 0;
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > max_l) { max_l = logits[i]; best_id = i; }
        }
        if (out_prob) *out_prob = 1.0f;
        return best_id;
    }

    constexpr float cap = n2_cpu::LOGIT_CAP;
    constexpr float inv_cap = 1.0f / n2_cpu::LOGIT_CAP;
    auto cap_logit = [](float x) -> float { return cap * std::tanh(x * inv_cap); };

    std::vector<int> pen_ids;
    const bool use_pen = (sp.repeat_penalty != 1.0f && sp.repeat_last_n > 0 && recent_toks && !recent_toks->empty());
    if (use_pen) {
        int n_rec = static_cast<int>(recent_toks->size());
        int start = std::max(0, n_rec - sp.repeat_last_n);
        pen_ids.assign(recent_toks->begin() + start, recent_toks->end());
        std::sort(pen_ids.begin(), pen_ids.end());
        pen_ids.erase(std::unique(pen_ids.begin(), pen_ids.end()), pen_ids.end());
    }
    std::unordered_map<int, float> dry_pen;
    const bool use_dry = (sp.dry_multiplier > 0.0f && recent_toks && !recent_toks->empty());
    if (use_dry) compute_dry_penalties(*recent_toks, sp, dry_pen);

    auto is_rep = [&](int id) -> bool {
        return !pen_ids.empty() && std::binary_search(pen_ids.begin(), pen_ids.end(), id);
    };
    auto dry_of = [&](int id) -> float {
        if (dry_pen.empty()) return 0.0f;
        auto it = dry_pen.find(id);
        return (it == dry_pen.end()) ? 0.0f : it->second;
    };
    auto is_touched = [&](int id) -> bool {
        return is_rep(id) || (dry_of(id) != 0.0f);
    };
    auto apply_all_pen = [&](int id, float cl) -> float {
        if (is_rep(id)) cl = (cl > 0.0f) ? (cl / sp.repeat_penalty) : (cl * sp.repeat_penalty);
        cl -= dry_of(id);
        return cl;
    };

    float raw_max = -1e30f;
    int raw_best_id = 0;
    for (int i = 0; i < vocab; ++i) {
        if (!is_touched(i) && logits[i] > raw_max) {
            raw_max = logits[i];
            raw_best_id = i;
        }
    }
    float max_l = (raw_max > -1e29f) ? cap_logit(raw_max) : -1e30f;
    int best_id = raw_best_id;
    for (int id : pen_ids) {
        if (id >= 0 && id < vocab) {
            float cl = apply_all_pen(id, cap_logit(logits[id]));
            if (cl > max_l) { max_l = cl; best_id = id; }
        }
    }
    for (const auto& kv : dry_pen) {
        int id = kv.first;
        if (id >= 0 && id < vocab && !is_rep(id)) {
            float cl = apply_all_pen(id, cap_logit(logits[id]));
            if (cl > max_l) { max_l = cl; best_id = id; }
        }
    }

    if (sp.temp <= 0.0f) {
        if (out_prob || want_prob) {
            double sum = 0.0;
            for (int i = 0; i < vocab; ++i) {
                float cl = is_touched(i) ? apply_all_pen(i, cap_logit(logits[i])) : cap_logit(logits[i]);
                float d = cl - max_l;
                if (d > -20.0f) sum += std::exp(d);
            }
            if (out_prob) *out_prob = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
        }
        if (out_dist) out_dist->emplace_back(best_id, 1.0f);
        return best_id;
    }

    const float inv_t = 1.0f / sp.temp;
    const float min_thresh = (sp.min_p > 0.0f) ? (max_l + sp.temp * std::log(sp.min_p)) : (max_l - 12.0f * sp.temp);
    float raw_thresh;
    if (min_thresh <= -(cap - 1e-4f)) raw_thresh = -1e30f;
    else if (min_thresh >= (cap - 1e-4f)) raw_thresh = 1e30f;
    else {
        float ratio = std::max(-0.999999f, std::min(0.999999f, min_thresh * inv_cap));
        raw_thresh = cap * std::atanh(ratio);
    }

    std::vector<std::pair<float, int>> cands;
    cands.reserve(256);
    for (int i = 0; i < vocab; ++i) {
        bool rep = is_rep(i);
        float dp = dry_of(i);
        if (logits[i] >= raw_thresh || (rep && sp.repeat_penalty < 1.0f) || dp < 0.0f) {
            float cl = cap_logit(logits[i]);
            if (rep) cl = (cl > 0.0f) ? (cl / sp.repeat_penalty) : (cl * sp.repeat_penalty);
            cl -= dp;
            if (cl >= min_thresh) {
                cands.emplace_back(std::exp((cl - max_l) * inv_t), i);
            }
        }
    }
    if (cands.empty()) {
        if (out_dist) out_dist->emplace_back(best_id, 1.0f);
        if (out_prob) *out_prob = 1.0f;
        return best_id;
    }
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    double sum = 0.0;
    for (const auto& c : cands) sum += c.first;
    if (sp.top_p < 1.0f && sum > 0.0) {
        double cum = 0.0;
        size_t keep = cands.size();
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].first / sum;
            if (cum >= sp.top_p) { keep = i + 1; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
        sum = 0.0;
        for (const auto& c : cands) sum += c.first;
    }
    if (out_dist) {
        out_dist->reserve(cands.size());
        for (const auto& c : cands) out_dist->emplace_back(c.second, static_cast<float>(c.first / sum));
    }
    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng), acc = 0.0;
    for (const auto& c : cands) {
        acc += c.first;
        if (acc >= r) {
            if (out_prob) *out_prob = static_cast<float>(c.first / sum);
            return c.second;
        }
    }
    if (out_prob) *out_prob = static_cast<float>(cands.front().first / sum);
    return cands.front().second;
}

static int sample_logits_cpu(
    const float* logits, int vocab, const SampleParams& sp, std::mt19937& rng,
    const std::vector<int>* recent_toks = nullptr
) {
    return sample_probs_cpu(logits, vocab, sp, rng, recent_toks, nullptr, nullptr, false);
}

static float prob_lookup(const std::vector<std::pair<int, float>>& dist, int id) {
    for (const auto& kv : dist) if (kv.first == id) return kv.second;
    return 0.0f;
}

static int sample_residual_cpu(
    const std::vector<std::pair<int, float>>& p_dist,
    const std::vector<std::pair<int, float>>& q_dist,
    std::mt19937& rng
) {
    std::vector<std::pair<int, float>> res;
    res.reserve(p_dist.size());
    double sum = 0.0;
    for (const auto& kv : p_dist) {
        float diff = kv.second - prob_lookup(q_dist, kv.first);
        if (diff > 0.0f) {
            res.emplace_back(kv.first, diff);
            sum += diff;
        }
    }
    if (sum <= 1e-12 || res.empty()) {
        if (!p_dist.empty()) return p_dist.front().first;
        return 0;
    }
    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng), acc = 0.0;
    for (const auto& kv : res) {
        acc += kv.second;
        if (acc >= r) return kv.first;
    }
    return res.front().first;
}

void compute_logits_gpu(
    cuda_dyn::CudaCtx& cu, const fermion::WeightsFile& wf, const GpuModel& gm, GpuState& st,
    cuda_dyn::CUdeviceptr d_h_finals, int n_vecs
) {
    launch_r3(cu, gm, 0, "v51_head", d_h_finals, st.d_h_rots, n_vecs);
    const auto& hi = wf.head_idx.meta;
    unsigned long long o4 = wf.head_idx.off_q4, o3 = wf.head_idx.off_q3, ot = wf.head_idx.off_tail, ov = wf.head_idx.off_vb;
    int vbs = hi.vb_start, n4 = hi.n_q4, n3 = hi.n_q3, nt = hi.n_tail, tr = hi.tail_r, vsz = VOCAB_SIZE;
    auto hbase = gm.head_base, hrank = gm.head_rank, vcb = gm.vocab_cb;
    void* al[] = { &hbase, &hrank, &o4, &o3, &ot, &ov, &vbs, &n4, &n3, &nt, &tr,
                   &vcb, &st.d_h_rots, &d_h_finals, &st.d_logits, &vsz, &n_vecs };
    if (n_vecs == 1) {
        cu.launch("k_head_logits", (VOCAB_SIZE + 7) / 8, 1, 1, 256, 1, 1, 0, al);
    } else if (n_vecs == 2) {
        cu.launch("k_head_logits_mv2", (VOCAB_SIZE + 7) / 8, 1, 1, 256, 1, 1, 0, al);
    } else if (n_vecs == 3) {
        cu.launch("k_head_logits_mv3", (VOCAB_SIZE + 7) / 8, 1, 1, 256, 1, 1, 0, al);
    } else if (n_vecs == 4) {
        cu.launch("k_head_logits_mv4", (VOCAB_SIZE + 7) / 8, 1, 1, 256, 1, 1, 0, al);
    } else if (n_vecs == 5) {
        cu.launch("k_head_logits_mv5", (VOCAB_SIZE + 7) / 8, 1, 1, 256, 1, 1, 0, al);
    } else {
        cu.launch("k_head_logits", (VOCAB_SIZE + 7) / 8, static_cast<unsigned>(n_vecs), 1, 256, 1, 1, 0, al);
    }
}

struct GpuSampleCfgHost {
    float temp;
    float top_p;
    float min_p;
    float repeat_penalty;
    float rand_u;
    int n_pen;
    int want_prob;
    int _pad;
};

static bool prep_gpu_sample(
    cuda_dyn::CudaCtx& cu, GpuState& st, const SampleParams& sp, std::mt19937& rng,
    const std::vector<int>* recent_toks, bool want_prob
) {
    std::vector<int> pen_ids;
    std::vector<float> pen_add;
    std::vector<unsigned char> pen_rep;
    std::unordered_map<int, size_t> pos_map;

    if (sp.repeat_penalty != 1.0f && sp.repeat_last_n > 0 && recent_toks && !recent_toks->empty()) {
        int n_rec = static_cast<int>(recent_toks->size());
        int start = std::max(0, n_rec - sp.repeat_last_n);
        for (int i = start; i < n_rec; ++i) {
            int id = (*recent_toks)[i];
            if (id < 0 || id >= VOCAB_SIZE) continue;
            if (pos_map.find(id) == pos_map.end()) {
                pos_map[id] = pen_ids.size();
                pen_ids.push_back(id);
                pen_add.push_back(0.0f);
                pen_rep.push_back(1);
            }
        }
    }
    if (sp.dry_multiplier > 0.0f && recent_toks && !recent_toks->empty()) {
        std::unordered_map<int, float> dry_pen;
        compute_dry_penalties(*recent_toks, sp, dry_pen);
        for (const auto& kv : dry_pen) {
            int id = kv.first;
            if (id < 0 || id >= VOCAB_SIZE) continue;
            auto it = pos_map.find(id);
            if (it == pos_map.end()) {
                pos_map[id] = pen_ids.size();
                pen_ids.push_back(id);
                pen_add.push_back(kv.second);
                pen_rep.push_back(0);
            } else {
                pen_add[it->second] = kv.second;
            }
        }
    }
    if (static_cast<int>(pen_ids.size()) > GpuState::MAX_GPU_PEN) return false;

    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    GpuSampleCfgHost cfg{};
    cfg.temp = sp.temp;
    cfg.top_p = sp.top_p;
    cfg.min_p = sp.min_p;
    cfg.repeat_penalty = sp.repeat_penalty;
    cfg.rand_u = u01(rng);
    cfg.n_pen = static_cast<int>(pen_ids.size());
    cfg.want_prob = want_prob ? 1 : 0;
    cu.h2d_async(st.d_samp_cfg, &cfg, sizeof(cfg));
    if (cfg.n_pen > 0) {
        cu.h2d_async(st.d_pen_ids, pen_ids.data(), static_cast<size_t>(cfg.n_pen) * sizeof(int));
        cu.h2d_async(st.d_pen_add, pen_add.data(), static_cast<size_t>(cfg.n_pen) * sizeof(float));
        cu.h2d_async(st.d_pen_rep, pen_rep.data(), static_cast<size_t>(cfg.n_pen));
    }
    return true;
}

static void launch_gpu_sample(
    cuda_dyn::CudaCtx& cu, const fermion::WeightsFile& wf, const GpuModel& gm, GpuState& st,
    cuda_dyn::CUdeviceptr d_h_final
) {
    compute_logits_gpu(cu, wf, gm, st, d_h_final, 1);
    int vsz = VOCAB_SIZE, nb = 256, one = 1;
    void* acap[] = { &st.d_logits, &vsz, &st.d_cand_cnt, &st.d_total_sum };
    cu.launch("k_cap_logits", 256, 1, 1, 256, 1, 1, 0, acap);
    void* apen[] = { &st.d_logits, &st.d_samp_cfg, &st.d_pen_ids, &st.d_pen_add, &st.d_pen_rep, &vsz };
    cu.launch("k_apply_penalties", 1, 1, 1, 256, 1, 1, 0, apen);
    void* a1[] = { &st.d_logits, &st.d_pmax, &st.d_pid, &vsz };
    cu.launch("k_argmax_s1", nb, one, 1, 256, 1, 1, 0, a1);
    void* a2[] = { &st.d_pmax, &st.d_pid, &st.d_best, &nb };
    cu.launch("k_argmax_s2", one, 1, 1, 256, 1, 1, 0, a2);
    void* acol[] = { &st.d_logits, &st.d_best, &st.d_samp_cfg, &vsz, &st.d_cand_cnt, &st.d_cand_ids, &st.d_cand_w, &st.d_total_sum };
    cu.launch("k_sample_collect", 256, 1, 1, 256, 1, 1, 0, acol);
    void* adrw[] = { &st.d_samp_cfg, &st.d_cand_cnt, &st.d_cand_ids, &st.d_cand_w, &st.d_total_sum, &st.d_best, &st.d_best_prob };
    cu.launch("k_sample_draw", 1, 1, 1, 256, 1, 1, 0, adrw);
}

static bool prep_gpu_sample_batch(
    cuda_dyn::CudaCtx& cu, GpuState& st, const SampleParams& sp,
    const std::vector<const std::vector<int>*>& recent_vecs, int n_vecs, bool want_prob
) {
    if (n_vecs <= 0) return false;
    GpuSampleCfgHost cfg{};
    cfg.temp = sp.temp;
    cfg.top_p = sp.top_p;
    cfg.min_p = sp.min_p;
    cfg.repeat_penalty = sp.repeat_penalty;
    cfg.rand_u = 0.0f;
    cfg.n_pen = 0;
    cfg.want_prob = want_prob ? 1 : 0;
    cu.h2d_async(st.d_samp_cfg, &cfg, sizeof(cfg));

    std::vector<int> n_pen_b(static_cast<size_t>(n_vecs), 0);
    std::vector<int> pen_ids;
    std::vector<float> pen_add;
    std::vector<unsigned char> pen_rep;
    std::unordered_map<int, size_t> pos_map;
    for (int v = 0; v < n_vecs; ++v) {
        const std::vector<int>* rec = (v < static_cast<int>(recent_vecs.size())) ? recent_vecs[v] : nullptr;
        if (!rec || rec->empty()) continue;
        pen_ids.clear(); pen_add.clear(); pen_rep.clear(); pos_map.clear();
        if (sp.repeat_penalty != 1.0f && sp.repeat_last_n > 0) {
            int n_rec = static_cast<int>(rec->size());
            int start = std::max(0, n_rec - sp.repeat_last_n);
            for (int i = start; i < n_rec; ++i) {
                int id = (*rec)[i];
                if (id < 0 || id >= VOCAB_SIZE) continue;
                if (pos_map.find(id) == pos_map.end()) {
                    pos_map[id] = pen_ids.size();
                    pen_ids.push_back(id);
                    pen_add.push_back(0.0f);
                    pen_rep.push_back(1);
                }
            }
        }
        if (sp.dry_multiplier > 0.0f) {
            std::unordered_map<int, float> dry_pen;
            compute_dry_penalties(*rec, sp, dry_pen);
            for (const auto& kv : dry_pen) {
                int id = kv.first;
                if (id < 0 || id >= VOCAB_SIZE) continue;
                auto it = pos_map.find(id);
                if (it == pos_map.end()) {
                    pos_map[id] = pen_ids.size();
                    pen_ids.push_back(id);
                    pen_add.push_back(kv.second);
                    pen_rep.push_back(0);
                } else {
                    pen_add[it->second] = kv.second;
                }
            }
        }
        if (static_cast<int>(pen_ids.size()) > GpuState::MAX_GPU_PEN) return false;
        n_pen_b[v] = static_cast<int>(pen_ids.size());
        if (n_pen_b[v] > 0) {
            size_t off = static_cast<size_t>(v) * GpuState::MAX_GPU_PEN;
            cu.h2d_async(st.d_pen_ids_b + off * sizeof(int), pen_ids.data(), static_cast<size_t>(n_pen_b[v]) * sizeof(int));
            cu.h2d_async(st.d_pen_add_b + off * sizeof(float), pen_add.data(), static_cast<size_t>(n_pen_b[v]) * sizeof(float));
            cu.h2d_async(st.d_pen_rep_b + off, pen_rep.data(), static_cast<size_t>(n_pen_b[v]));
        }
    }
    cu.h2d_async(st.d_n_pen_b, n_pen_b.data(), static_cast<size_t>(n_vecs) * sizeof(int));
    return true;
}

static void launch_gpu_sample_dist_batch(
    cuda_dyn::CudaCtx& cu, const fermion::WeightsFile& wf, const GpuModel& gm, GpuState& st,
    cuda_dyn::CUdeviceptr d_h_finals, int n_vecs
) {
    compute_logits_gpu(cu, wf, gm, st, d_h_finals, n_vecs);
    int vsz = VOCAB_SIZE, nb = 256, max_pen = GpuState::MAX_GPU_PEN;
    void* acap[] = { &st.d_logits, &vsz, &n_vecs, &st.d_cand_cnt_b, &st.d_total_sum_b };
    cu.launch("k_cap_logits_batch", 256, static_cast<unsigned>(n_vecs), 1, 256, 1, 1, 0, acap);
    void* apen[] = { &st.d_logits, &st.d_samp_cfg, &st.d_n_pen_b, &st.d_pen_ids_b, &st.d_pen_add_b, &st.d_pen_rep_b, &max_pen, &vsz };
    cu.launch("k_apply_penalties_batch", static_cast<unsigned>(n_vecs), 1, 1, 256, 1, 1, 0, apen);
    void* a1[] = { &st.d_logits, &st.d_pmax, &st.d_pid, &vsz };
    cu.launch("k_argmax_s1", nb, static_cast<unsigned>(n_vecs), 1, 256, 1, 1, 0, a1);
    void* a2[] = { &st.d_pmax, &st.d_pid, &st.d_best, &nb };
    cu.launch("k_argmax_s2", static_cast<unsigned>(n_vecs), 1, 1, 256, 1, 1, 0, a2);
    void* acol[] = { &st.d_logits, &st.d_best, &st.d_samp_cfg, &vsz, &n_vecs, &st.d_cand_cnt_b, &st.d_cand_ids_b, &st.d_cand_w_b, &st.d_total_sum_b };
    cu.launch("k_sample_collect_batch", 256, static_cast<unsigned>(n_vecs), 1, 256, 1, 1, 0, acol);
    void* asrt[] = { &st.d_samp_cfg, &st.d_cand_cnt_b, &st.d_cand_ids_b, &st.d_cand_w_b, &st.d_total_sum_b, &st.d_best, &st.d_best_prob_b };
    cu.launch("k_sample_sort_norm_batch", static_cast<unsigned>(n_vecs), 1, 1, 256, 1, 1, 0, asrt);
}

static void read_gpu_sparse_dists(
    cuda_dyn::CudaCtx& cu, GpuState& st, int n_vecs, const SampleParams& sp, std::mt19937& rng,
    const std::vector<const std::vector<int>*>& recent_vecs,
    std::vector<std::vector<std::pair<int, float>>>& out_dists,
    std::vector<float>* out_best_probs = nullptr
) {
    out_dists.assign(static_cast<size_t>(n_vecs), {});
    std::vector<int> cnts(static_cast<size_t>(n_vecs), 0);
    cu.d2h_async(cnts.data(), st.d_cand_cnt_b, static_cast<size_t>(n_vecs) * sizeof(int));
    if (out_best_probs) {
        out_best_probs->assign(static_cast<size_t>(n_vecs), 1.0f);
        cu.d2h_async(out_best_probs->data(), st.d_best_prob_b, static_cast<size_t>(n_vecs) * sizeof(float));
    }
    cu.sync();

    std::vector<int> ids_buf(GpuState::MAX_GPU_CAND);
    std::vector<float> w_buf(GpuState::MAX_GPU_CAND);
    std::vector<float> fb_logits;
    for (int v = 0; v < n_vecs; ++v) {
        int n = cnts[v];
        if (n > 0 && n <= GpuState::MAX_GPU_CAND) {
            size_t off = static_cast<size_t>(v) * GpuState::MAX_GPU_CAND;
            cu.d2h_async(ids_buf.data(), st.d_cand_ids_b + off * sizeof(int), static_cast<size_t>(n) * sizeof(int));
            cu.d2h_async(w_buf.data(), st.d_cand_w_b + off * sizeof(float), static_cast<size_t>(n) * sizeof(float));
            cu.sync();
            auto& d = out_dists[v];
            d.reserve(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) d.emplace_back(ids_buf[i], w_buf[i]);
        } else {
            if (fb_logits.empty()) fb_logits.resize(VOCAB_SIZE);
            cu.d2h_async(fb_logits.data(), st.d_logits + static_cast<size_t>(v) * VOCAB_SIZE * sizeof(float), static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
            cu.sync();
            float bp = 1.0f;
            const std::vector<int>* rec = (v < static_cast<int>(recent_vecs.size())) ? recent_vecs[v] : nullptr;
            sample_probs_cpu(fb_logits.data(), VOCAB_SIZE, sp, rng, rec, &out_dists[v], &bp, out_best_probs != nullptr);
            if (out_best_probs) (*out_best_probs)[v] = bp;
        }
    }
}

static int draw_from_sparse_dist(
    const std::vector<std::pair<int, float>>& dist_vec, std::mt19937& rng, float* out_prob
) {
    if (dist_vec.empty()) {
        if (out_prob) *out_prob = 1.0f;
        return 0;
    }
    if (dist_vec.size() == 1) {
        if (out_prob) *out_prob = dist_vec[0].second;
        return dist_vec[0].first;
    }
    double sum = 0.0;
    for (const auto& kv : dist_vec) sum += kv.second;
    std::uniform_real_distribution<double> u(0.0, sum > 0.0 ? sum : 1.0);
    double r = u(rng), acc = 0.0;
    for (const auto& kv : dist_vec) {
        acc += kv.second;
        if (acc >= r) {
            if (out_prob) *out_prob = (sum > 0.0) ? static_cast<float>(kv.second / sum) : kv.second;
            return kv.first;
        }
    }
    if (out_prob) *out_prob = dist_vec.front().second;
    return dist_vec.front().first;
}

void sample_head_gpu(
    cuda_dyn::CudaCtx& cu, const fermion::WeightsFile& wf, const GpuModel& gm, GpuState& st,
    cuda_dyn::CUdeviceptr d_h_finals, int n_vecs, int* best_ids, bool sync_d2h = true,
    const SampleParams* sp = nullptr, std::mt19937* rng = nullptr,
    const std::vector<int>* recent_toks = nullptr
) {
    compute_logits_gpu(cu, wf, gm, st, d_h_finals, n_vecs);
    bool need_cpu_sample = (sp && rng && sp->needs_sampling());
    if (need_cpu_sample) {
        std::vector<float> h_logits(static_cast<size_t>(n_vecs) * VOCAB_SIZE);
        cu.d2h_async(h_logits.data(), st.d_logits, h_logits.size() * sizeof(float));
        cu.sync();
        for (int i = 0; i < n_vecs; ++i) {
            best_ids[i] = sample_logits_cpu(h_logits.data() + static_cast<size_t>(i) * VOCAB_SIZE, VOCAB_SIZE, *sp, *rng, recent_toks);
        }
        return;
    }

    int nb = 256, vsz = VOCAB_SIZE;
    void* a1[] = { &st.d_logits, &st.d_pmax, &st.d_pid, &vsz };
    cu.launch("k_argmax_s1", nb, n_vecs, 1, 256, 1, 1, 0, a1);
    void* a2[] = { &st.d_pmax, &st.d_pid, &st.d_best, &nb };
    cu.launch("k_argmax_s2", n_vecs, 1, 1, 256, 1, 1, 0, a2);
    if (sync_d2h) {
        cu.d2h_async(best_ids, st.d_best, static_cast<size_t>(n_vecs) * sizeof(int));
        cu.sync();
    }
}

int draft_step_gpu(
    cuda_dyn::CudaCtx& cu, const fermion::WeightsFile& wf, const GpuModel& gm, GpuState& st, GpuDraft& gd,
    const uint16_t* emb_norm_cpu, cuda_dyn::CUdeviceptr d_emb_norm, int tok, int pos, int step_idx,
    float* out_prob = nullptr, std::vector<std::pair<int, float>>* out_dist = nullptr,
    const SampleParams* sp = nullptr, std::mt19937* rng = nullptr,
    const std::vector<int>* recent_toks = nullptr, bool want_prob = false, bool can_graph = false
) {
    (void)d_emb_norm;
    std::vector<float> emb(HIDDEN);
    fermion::vocab_decode_row(wf.embed_idx, tok, wf.vocab_cb.data(), emb.data());
    if (tok < wf.embed_idx.meta.vb_start) fermion::r3_apply_vec(emb.data(), 0, "v51_embed", HIDDEN, true, 256);
    double ss = 0.0;
    for (int i = 0; i < HIDDEN; ++i) ss += static_cast<double>(emb[i]) * emb[i];
    float inv = 1.0f / std::sqrt(static_cast<float>(ss / HIDDEN) + 1e-6f);
    for (int i = 0; i < HIDDEN; ++i) emb[i] *= inv * fermion::bf16_to_fp32(emb_norm_cpu[i]);
    cu.h2d_async(gd.d_emb, emb.data(), HIDDEN * sizeof(float));
    cu.h2d_async(gd.d_pos, &pos, sizeof(int));

    auto launch_draft_forward_dev = [&]() {
        auto sb = gd.get("step_bias");
        int cols = HIDDEN, ng0 = 0, one = 1;
        if (step_idx == 0) {
            auto tn0 = gd.get("tap_norms.0.weight"), tn1 = gd.get("tap_norms.1.weight");
            auto tn2 = gd.get("tap_norms.2.weight"), tn3 = gd.get("tap_norms.3.weight");
            auto fuse = gd.get("fuse_ch_weight");
            auto in_dfl = gd.get("input_dflare_norm.weight");
            auto gt = gd.get("gate_tgt");
            int row0 = 0;
            void* am[] = { &gd.last_tap, &tn0, &tn1, &tn2, &tn3, &fuse, &row0, &in_dfl, &gd.d_tmp };
            cu.launch("k_draft_mix", 1, 1, 1, 256, 1, 1, 0, am);
            void* ag[] = { &gd.d_x, &gd.d_emb, &sb, &gd.d_tmp, &gt };
            cu.launch("k_draft_gate_combine", HIDDEN / 256, 1, 1, 256, 1, 1, 0, ag);
        } else {
            auto rec_w = gd.get("rec_norm.weight");
            auto gr = gd.get("gate_rec");
            void* ar[] = { &gd.a_prev, &rec_w, &gd.d_tmp, &cols, &ng0 };
            cu.launch("k_rmsnorm_bf16", 1, 1, 1, 256, 1, 1, 0, ar);
            void* ag[] = { &gd.d_x, &gd.d_emb, &sb, &gd.d_tmp, &gr };
            cu.launch("k_draft_gate_combine", HIDDEN / 256, 1, 1, 256, 1, 1, 0, ag);
        }

        auto launch_dnf = [&](const std::string& name, cuda_dyn::CUdeviceptr X, int rows, int c, cuda_dyn::CUdeviceptr out) {
            auto dw = gd.get(name);
            cuda_dyn::CUdeviceptr dsc = dw + static_cast<size_t>(rows) * c / 2;
            int bits = 4, gs = 128;
            void* args[] = { &dw, &dsc, &X, &out, &rows, &c, &one, &bits, &gs };
            cu.launch("k_matvec_nf", (rows + 7) / 8, 1, 1, 256, 1, 1, 0, args);
        };

        int nh = N_HEADS, nkv = N_KV_HEADS, hd = HEAD_DIM, inter = DRAFT_INTER, bits4 = 4;
        for (int li = 0; li < DRAFT_LAYERS; ++li) {
            std::string lp = "layers." + std::to_string(li) + ".";
            auto in_ln = gd.get(lp + "input_layernorm.weight");
            auto post_ln = gd.get(lp + "post_attention_layernorm.weight");
            auto qn = gd.get(lp + "self_attn.q_norm.weight");
            auto kn = gd.get(lp + "self_attn.k_norm.weight");

            void* an[] = { &gd.d_x, &in_ln, &gd.d_h, &cols, &ng0 };
            cu.launch("k_rmsnorm_bf16", 1, 1, 1, 256, 1, 1, 0, an);
            // Fused Q + K + V (all NF4 g128 sharing gd.d_h)
            auto qw = gd.get(lp + "self_attn.q_proj.weight");
            auto kw = gd.get(lp + "self_attn.k_proj.weight");
            auto vw = gd.get(lp + "self_attn.v_proj.weight");
            int qr = Q_DIM, kr = KV_DIM, vr = KV_DIM;
            auto qsc = qw + static_cast<size_t>(qr) * HIDDEN / 2;
            auto ksc = kw + static_cast<size_t>(kr) * HIDDEN / 2;
            auto vsc = vw + static_cast<size_t>(vr) * HIDDEN / 2;
            void* aqkv[] = { &qw, &qsc, &gd.d_q, &qr, &kw, &ksc, &gd.d_k, &kr, &vw, &vsc, &gd.d_v, &vr, &gd.d_h, &cols };
            cu.launch("k_matvec_nf4_multi3_b1", static_cast<unsigned>((qr + kr + vr) / 8), 1, 1, 256, 1, 1, 0, aqkv);

            void* aqn[] = { &gd.d_q, &qn, &nh, &hd };
            cu.launch("k_rmsnorm_heads_bf16", N_HEADS, 1, 1, 128, 1, 1, 0, aqn);
            void* akn[] = { &gd.d_k, &kn, &nkv, &hd };
            cu.launch("k_rmsnorm_heads_bf16", N_KV_HEADS, 1, 1, 128, 1, 1, 0, akn);
            void* aqr[] = { &gd.d_q, &nh, &pos, &gd.d_pos };
            cu.launch("k_draft_rope", N_HEADS, 1, 1, 64, 1, 1, 0, aqr);
            void* akr[] = { &gd.d_k, &nkv, &pos, &gd.d_pos };
            cu.launch("k_draft_rope", N_KV_HEADS, 1, 1, 64, 1, 1, 0, akr);

            int rec_slot = DRAFT_WIN[li] + step_idx;
            void* ast[] = { &gd.d_k, &gd.d_v, &gd.ck[li], &gd.cv[li], &rec_slot };
            cu.launch("k_store_fp16_at", 4, 1, 1, 256, 1, 1, 0, ast);

            int win = DRAFT_WIN[li];
            void* aatt[] = { &gd.d_q, &gd.ck[li], &gd.cv[li], &gd.valid[li], &gd.d_attn, &win, &step_idx };
            cu.launch("k_draft_attn_fp16", N_HEADS, 1, 1, 128, 1, 1, 0, aatt);

            launch_dnf(lp + "self_attn.o_proj.weight", gd.d_attn, HIDDEN, Q_DIM, gd.d_o);
            void* aadd1[] = { &gd.d_x, &gd.d_o, &cols };
            cu.launch("k_add_f32", HIDDEN / 256, 1, 1, 256, 1, 1, 0, aadd1);

            void* apn[] = { &gd.d_x, &post_ln, &gd.d_h, &cols, &ng0 };
            cu.launch("k_rmsnorm_bf16", 1, 1, 1, 256, 1, 1, 0, apn);
            // Fused gate_proj + up_proj (both NF4 g128 sharing gd.d_h)
            auto gw = gd.get(lp + "mlp.gate_proj.weight");
            auto uw = gd.get(lp + "mlp.up_proj.weight");
            auto gsc = gw + static_cast<size_t>(inter) * HIDDEN / 2;
            auto usc = uw + static_cast<size_t>(inter) * HIDDEN / 2;
            void* agu[] = { &gw, &gsc, &gd.d_h, &gd.d_gate, &bits4, &uw, &usc, &gd.d_h, &gd.d_up, &bits4, &inter, &cols };
            cu.launch("k_matvec_nf_pair_b1", static_cast<unsigned>(inter / 8), 2, 1, 256, 1, 1, 0, agu);
            void* asw[] = { &gd.d_gate, &gd.d_up, &inter };
            cu.launch("k_swiglu", DRAFT_INTER / 256, 1, 1, 256, 1, 1, 0, asw);
            launch_dnf(lp + "mlp.down_proj.weight", gd.d_gate, HIDDEN, DRAFT_INTER, gd.d_dout);
            void* aadd2[] = { &gd.d_x, &gd.d_dout, &cols };
            cu.launch("k_add_f32", HIDDEN / 256, 1, 1, 256, 1, 1, 0, aadd2);
        }

        cu.d2d_async(gd.a_prev, gd.d_x, HIDDEN * sizeof(float));
        auto nw = gd.get("norm.weight");
        void* afn[] = { &gd.d_x, &nw, &gd.d_tmp, &cols, &ng0 };
        cu.launch("k_rmsnorm_bf16", 1, 1, 1, 256, 1, 1, 0, afn);
    };

    int out_id = 0;
    bool use_g = (can_graph && step_idx >= 0 && step_idx < DRAFT_MAX_STEPS);
    if (out_dist || (sp && sp->needs_sampling())) {
        SampleParams dsp = sp ? *sp : SampleParams{};
        std::mt19937 local_rng(0);
        std::vector<const std::vector<int>*> rec_ptrs = { recent_toks };
        if (prep_gpu_sample_batch(cu, st, dsp, rec_ptrs, 1, want_prob)) {
            if (use_g) {
                auto& g_exec = gd.draft_samp_execs[step_idx];
                if (!g_exec) {
                    cuda_dyn::CUgraph g_cap = nullptr;
                    cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                    launch_draft_forward_dev();
                    launch_gpu_sample_dist_batch(cu, wf, gm, st, gd.d_tmp, 1);
                    cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                    cu.check(cu.api.cuGraphInstantiateWithFlags(&g_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                    if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                }
                cu.check(cu.api.cuGraphLaunch(g_exec, cu.stream), "cuGraphLaunch");
            } else {
                launch_draft_forward_dev();
                launch_gpu_sample_dist_batch(cu, wf, gm, st, gd.d_tmp, 1);
            }
            std::vector<std::vector<std::pair<int, float>>> dists;
            std::vector<float> bprobs;
            read_gpu_sparse_dists(cu, st, 1, dsp, rng ? *rng : local_rng, rec_ptrs, dists, want_prob ? &bprobs : nullptr);
            if (dsp.temp <= 0.0f) {
                out_id = dists[0].empty() ? 0 : dists[0][0].first;
                if (out_prob) *out_prob = want_prob ? bprobs[0] : 1.0f;
            } else {
                out_id = draw_from_sparse_dist(dists[0], rng ? *rng : local_rng, out_prob);
            }
            if (out_dist) *out_dist = std::move(dists[0]);
        } else {
            launch_draft_forward_dev();
            compute_logits_gpu(cu, wf, gm, st, gd.d_tmp, 1);
            std::vector<float> h_logits(VOCAB_SIZE);
            cu.d2h_async(h_logits.data(), st.d_logits, static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
            cu.sync();
            out_id = sample_probs_cpu(h_logits.data(), VOCAB_SIZE, dsp, rng ? *rng : local_rng, recent_toks, out_dist, out_prob, want_prob);
        }
    } else if (want_prob) {
        SampleParams dsp{};
        std::mt19937 local_rng(0);
        prep_gpu_sample(cu, st, dsp, local_rng, nullptr, true);
        if (use_g) {
            auto& g_exec = gd.draft_prob_execs[step_idx];
            if (!g_exec) {
                cuda_dyn::CUgraph g_cap = nullptr;
                cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                launch_draft_forward_dev();
                launch_gpu_sample(cu, wf, gm, st, gd.d_tmp);
                cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                cu.check(cu.api.cuGraphInstantiateWithFlags(&g_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
            }
            cu.check(cu.api.cuGraphLaunch(g_exec, cu.stream), "cuGraphLaunch");
        } else {
            launch_draft_forward_dev();
            launch_gpu_sample(cu, wf, gm, st, gd.d_tmp);
        }
        float prob = 1.0f;
        cu.d2h_async(&out_id, st.d_best, sizeof(int));
        cu.d2h_async(&prob, st.d_best_prob, sizeof(float));
        cu.sync();
        if (out_prob) *out_prob = prob;
    } else {
        if (use_g) {
            auto& g_exec = gd.draft_greedy_execs[step_idx];
            if (!g_exec) {
                cuda_dyn::CUgraph g_cap = nullptr;
                cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                launch_draft_forward_dev();
                sample_head_gpu(cu, wf, gm, st, gd.d_tmp, 1, &out_id, false);
                cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                cu.check(cu.api.cuGraphInstantiateWithFlags(&g_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
            }
            cu.check(cu.api.cuGraphLaunch(g_exec, cu.stream), "cuGraphLaunch");
            cu.d2h_async(&out_id, st.d_best, sizeof(int));
            cu.sync();
        } else {
            launch_draft_forward_dev();
            sample_head_gpu(cu, wf, gm, st, gd.d_tmp, 1, &out_id);
        }
        if (out_prob) *out_prob = 1.0f;
    }
    return out_id;
}

static int draft_step_cpu(
    const fermion::WeightsFile& wf, const fermion::DraftFile& df, n2_cpu::CpuEngine& cpu_eng,
    const uint16_t* emb_norm, int tok, int pos, int step_idx,
    float* out_prob = nullptr, std::vector<std::pair<int, float>>* out_dist = nullptr,
    const SampleParams* sp = nullptr, std::mt19937* rng = nullptr,
    const std::vector<int>* recent_toks = nullptr, bool want_prob = false
) {
    if (out_dist || (sp && sp->needs_sampling()) || want_prob) {
        std::vector<float> h_draft(HIDDEN);
        cpu_eng.draft.step_hidden(wf, df, emb_norm, tok, pos, step_idx, h_draft.data());
        std::vector<float> h_logits(VOCAB_SIZE);
        cpu_eng.compute_logits_batch(wf, h_draft.data(), 1, h_logits.data());
        SampleParams dsp = sp ? *sp : SampleParams{};
        std::mt19937 local_rng(0);
        return sample_probs_cpu(h_logits.data(), VOCAB_SIZE, dsp, rng ? *rng : local_rng, recent_toks, out_dist, out_prob, want_prob);
    }
    if (out_prob) *out_prob = 1.0f;
    std::vector<float> h_draft(HIDDEN);
    cpu_eng.draft.step_hidden(wf, df, emb_norm, tok, pos, step_idx, h_draft.data());
    return cpu_eng.sample_argmax_head(wf, h_draft.data());
}

static bool file_exists(const std::string& p) {
    if (p.empty()) return false;
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

static std::string find_asset(const std::string& exe_dir, const std::vector<std::string>& names) {
    std::vector<std::string> prefixes = {"", "weights/", "tools/neutrino2-cpu/weights/"};
    if (!exe_dir.empty()) {
        prefixes.push_back(exe_dir + "/");
        prefixes.push_back(exe_dir + "/weights/");
    }
    for (const auto& pre : prefixes) {
        for (const auto& nm : names) {
            std::string cand = pre + nm;
            if (file_exists(cand)) return cand;
        }
    }
    return "";
}

static std::string format_chat_prompt(const std::string& user_msg, float thinking_effort = 0.0f) {
    return "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>"
           "<|message_system|><|content_text|>Thinking effort level: " + format_effort_str(thinking_effort) + "<|end_message|>"
           "<|message_user|><|content_text|>" + user_msg + "<|end_message|>" +
           ((thinking_effort > 0.0f) ? "" : "<|message_model|><|content_text|>");
}

static bool ensure_dir_exists(const std::string& path) {
    if (path.empty()) return false;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        char ch = path[i];
        cur.push_back(ch);
        if ((ch == '/' || ch == '\\' || i + 1 == path.size()) && cur.size() > 1) {
            if (cur.size() == 2 && cur[1] == ':') continue;
            if (cur.size() == 3 && cur[1] == ':' && (cur[2] == '/' || cur[2] == '\\')) continue;
#ifdef _WIN32
            _mkdir(cur.c_str());
#else
            mkdir(cur.c_str(), 0755);
#endif
        }
    }
    return true;
}

static std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

static std::string to_lower_str(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

static nlohmann::json parse_json_object_or_empty(const nlohmann::json& v) {
    if (v.is_object()) return v;
    if (v.is_string()) {
        std::string s = trim_ws(v.get<std::string>());
        if (s.empty()) return nlohmann::json::object();
        try {
            auto p = nlohmann::json::parse(s);
            if (p.is_object()) return p;
        } catch (...) {}
    }
    return nlohmann::json::object();
}

static void parse_tool_choice(const nlohmann::json& j, std::string& out_mode, std::string& out_fn) {
    out_mode = "auto";
    out_fn.clear();
    if (!j.contains("tool_choice") || j["tool_choice"].is_null()) return;
    const auto& tc = j["tool_choice"];
    if (tc.is_string()) {
        std::string m = to_lower_str(trim_ws(tc.get<std::string>()));
        if (m == "none" || m == "auto" || m == "required") out_mode = m;
    } else if (tc.is_object()) {
        if (tc.contains("function") && tc["function"].is_object()) {
            out_fn = tc["function"].value("name", "");
        } else if (tc.contains("name") && tc["name"].is_string()) {
            out_fn = tc["name"].get<std::string>();
        }
        if (!out_fn.empty()) out_mode = "function";
    }
}

static std::vector<std::string> extract_stop_seqs(const nlohmann::json& j) {
    std::vector<std::string> out;
    if (!j.contains("stop") || j["stop"].is_null()) return out;
    if (j["stop"].is_string()) {
        std::string s = j["stop"].get<std::string>();
        if (!s.empty()) out.push_back(s);
    } else if (j["stop"].is_array()) {
        for (const auto& item : j["stop"]) {
            if (item.is_string()) {
                std::string s = item.get<std::string>();
                if (!s.empty()) out.push_back(s);
                if (out.size() >= 8) break;
            }
        }
    }
    return out;
}

static int json_int_opt(const nlohmann::json& j, const char* key, int def) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return def;
    if (it->is_number_integer()) return it->get<int>();
    if (it->is_number()) return static_cast<int>(it->get<double>());
    return def;
}

static bool json_bool_opt(const nlohmann::json& j, const char* key, bool def) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return def;
    if (it->is_boolean()) return it->get<bool>();
    return def;
}

static SampleParams parse_req_sample_params(const nlohmann::json& j, const SampleParams& def_sp) {
    SampleParams sp = def_sp;
    if (j.contains("temperature") && j["temperature"].is_number()) sp.temp = std::max(0.0f, j["temperature"].get<float>());
    if (j.contains("top_p") && j["top_p"].is_number()) sp.top_p = std::max(0.01f, std::min(1.0f, j["top_p"].get<float>()));
    if (j.contains("min_p") && j["min_p"].is_number()) sp.min_p = std::max(0.0f, std::min(1.0f, j["min_p"].get<float>()));
    if (j.contains("repeat_penalty") && j["repeat_penalty"].is_number()) sp.repeat_penalty = std::max(0.1f, j["repeat_penalty"].get<float>());
    else if (j.contains("repetition_penalty") && j["repetition_penalty"].is_number()) sp.repeat_penalty = std::max(0.1f, j["repetition_penalty"].get<float>());
    if (j.contains("repeat_last_n") && j["repeat_last_n"].is_number_integer()) sp.repeat_last_n = std::max(0, j["repeat_last_n"].get<int>());
    if (j.contains("dry_multiplier") && j["dry_multiplier"].is_number()) sp.dry_multiplier = std::max(0.0f, j["dry_multiplier"].get<float>());
    if (j.contains("dry_base") && j["dry_base"].is_number()) sp.dry_base = std::max(1.0f, j["dry_base"].get<float>());
    if (j.contains("dry_allowed_length") && j["dry_allowed_length"].is_number_integer()) sp.dry_allowed_length = std::max(1, j["dry_allowed_length"].get<int>());
    if (j.contains("dry_penalty_last_n") && j["dry_penalty_last_n"].is_number_integer()) sp.dry_penalty_last_n = std::max(0, j["dry_penalty_last_n"].get<int>());
    return sp;
}

static std::string extract_msg_text(const nlohmann::json& m) {
    std::string content;
    if (!m.contains("content") || m["content"].is_null()) return content;
    if (m["content"].is_string()) return m["content"].get<std::string>();
    if (m["content"].is_array()) {
        for (const auto& part : m["content"]) {
            if (part.is_string()) content += part.get<std::string>();
            else if (part.is_object()) {
                std::string pt = part.value("type", "text");
                if (pt == "text" || pt == "input_text" || pt == "output_text") content += part.value("text", "");
            }
        }
    }
    return content;
}

static bool detect_tool_call_seq_loop(const std::vector<std::pair<std::string, std::string>>& seq) {
    size_t n = seq.size();
    if (n >= 3 && seq[n - 1] == seq[n - 2] && seq[n - 2] == seq[n - 3]) return true;
    for (size_t p = 2; p <= 6; ++p) {
        if (n >= 2 * p) {
            bool cyc = true;
            for (size_t i = 0; i < p; ++i) {
                if (seq[n - 1 - i] != seq[n - 1 - p - i]) { cyc = false; break; }
            }
            if (cyc) return true;
        }
    }
    if (n >= 4) {
        size_t win = std::min(n, static_cast<size_t>(8));
        int cnt = 0;
        for (size_t i = n - win; i < n; ++i) {
            if (seq[i] == seq[n - 1]) ++cnt;
        }
        if (cnt >= 4) return true;
    }
    return false;
}

static bool detect_history_tool_loop(const nlohmann::json& msgs) {
    if (!msgs.is_array()) return false;
    std::vector<std::pair<std::string, std::string>> seq;
    for (const auto& m : msgs) {
        if (!m.is_object() || m.value("role", "") != "assistant") continue;
        if (!m.contains("tool_calls") || !m["tool_calls"].is_array()) continue;
        for (const auto& tc : m["tool_calls"]) {
            if (!tc.is_object()) continue;
            const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
            std::string nm = fn.value("name", "");
            nlohmann::json args = fn.contains("arguments") ? parse_json_object_or_empty(fn["arguments"]) : nlohmann::json::object();
            if (!nm.empty()) seq.emplace_back(nm, args.dump());
        }
    }
    return detect_tool_call_seq_loop(seq);
}

static std::string repair_json_syntax(const std::string& input) {
    std::string s = trim_ws(input);
    // Strip markdown code fences if present
    if (s.rfind("```", 0) == 0) {
        auto nl = s.find('\n');
        if (nl != std::string::npos) s = s.substr(nl + 1);
        auto endf = s.rfind("```");
        if (endf != std::string::npos) s = s.substr(0, endf);
        s = trim_ws(s);
    }
    auto fb = s.find('{');
    if (fb != std::string::npos) s = s.substr(fb);

    // Replace Pythonic literals outside strings + drop trailing commas before } or ]
    std::string out;
    out.reserve(s.size() + 16);
    bool in_str = false;
    bool esc = false;
    std::vector<char> stack;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            out.push_back(c);
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') {
            in_str = true;
            out.push_back(c);
        } else if (c == '{' || c == '[') {
            stack.push_back(c == '{' ? '}' : ']');
            out.push_back(c);
        } else if (c == '}' || c == ']') {
            while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
            if (!out.empty() && out.back() == ',') out.pop_back();
            if (!stack.empty() && stack.back() == c) stack.pop_back();
            out.push_back(c);
        } else if (std::isalpha(static_cast<unsigned char>(c))) {
            size_t j = i;
            while (j < s.size() && (std::isalnum(static_cast<unsigned char>(s[j])) || s[j] == '_')) ++j;
            std::string word = s.substr(i, j - i);
            if (word == "True") out += "true";
            else if (word == "False") out += "false";
            else if (word == "None") out += "null";
            else out += word;
            i = j - 1;
        } else {
            out.push_back(c);
        }
    }
    if (in_str) {
        if (esc && !out.empty()) out.pop_back();
        out.push_back('"');
    }
    while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
    if (!out.empty() && out.back() == ',') out.pop_back();
    while (!stack.empty()) {
        out.push_back(stack.back());
        stack.pop_back();
    }
    return out;
}

static bool repair_tool_call_json(
    const std::string& raw, const std::string& fallback_name,
    std::string& out_name, std::string& out_args_str
) {
    out_name = fallback_name;
    out_args_str = "{}";
    auto strip_fence = [](std::string s) {
        s = trim_ws(s);
        if (s.rfind("```", 0) == 0) {
            auto nl = s.find('\n');
            if (nl != std::string::npos) s = s.substr(nl + 1);
            auto ef = s.rfind("```");
            if (ef != std::string::npos) s = s.substr(0, ef);
            s = trim_ws(s);
        }
        return s;
    };
    auto extract_fields = [&](const nlohmann::json& j) {
        if (!j.is_object()) return false;
        if (j.contains("name") && j["name"].is_string() && !j["name"].get<std::string>().empty()) {
            out_name = j["name"].get<std::string>();
        }
        if (j.contains("args")) {
            out_args_str = parse_json_object_or_empty(j["args"]).dump();
        } else if (j.contains("arguments")) {
            out_args_str = parse_json_object_or_empty(j["arguments"]).dump();
        } else {
            nlohmann::json rest = nlohmann::json::object();
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (it.key() != "name" && it.key() != "type" && it.key() != "id") rest[it.key()] = it.value();
            }
            out_args_str = rest.dump();
        }
        return !out_name.empty();
    };

    std::string s = strip_fence(raw);
    try {
        auto j = nlohmann::json::parse(s);
        if (extract_fields(j)) return true;
    } catch (...) {}

    try {
        std::string fixed = repair_json_syntax(s);
        auto j = nlohmann::json::parse(fixed);
        if (extract_fields(j)) return true;
    } catch (...) {}

    // Heuristic regex-free fallback for name/args if still unparseable
    auto qval = [&](const std::string& key) -> std::string {
        std::string needle = "\"" + key + "\"";
        auto p = s.find(needle);
        if (p == std::string::npos) return "";
        p = s.find(':', p + needle.size());
        if (p == std::string::npos) return "";
        p = s.find('"', p + 1);
        if (p == std::string::npos) return "";
        auto e = s.find('"', p + 1);
        if (e == std::string::npos) return "";
        return s.substr(p + 1, e - p - 1);
    };
    if (out_name.empty()) out_name = qval("name");
    return !out_name.empty();
}

static std::string format_openai_messages(
    const nlohmann::json& msgs, float thinking_effort = 0.0f,
    const nlohmann::json* tools_opt = nullptr,
    const std::string& tool_choice_mode = "auto",
    const std::string& tool_choice_fn = "",
    bool tool_loop_nudge = false
) {
    const std::string default_id = "You are Neutrino-2, a model by Fermion Research.";
    const std::string eff_str = format_effort_str(thinking_effort);
    const bool tools_active = (tools_opt && tools_opt->is_array() && !tools_opt->empty() && tool_choice_mode != "none");

    std::string out;
    if (tools_active) {
        nlohmann::json specs = nlohmann::json::array();
        for (const auto& tool : *tools_opt) {
            if (!tool.is_object()) continue;
            const auto& fn = (tool.contains("function") && tool["function"].is_object()) ? tool["function"] : tool;
            std::string nm = fn.value("name", "");
            if (nm.empty()) continue;
            nlohmann::json spec = nlohmann::json::object();
            spec["description"] = fn.value("description", "");
            spec["name"] = nm;
            spec["parameters"] = (fn.contains("parameters") && fn["parameters"].is_object()) ? fn["parameters"] : nlohmann::json::object();
            spec["type"] = tool.value("type", "function");
            specs.push_back(std::move(spec));
        }
        if (!specs.empty()) {
            out += "<|message_system|>tool_declare<|content_xml|>" + specs.dump() + "<|end_message|>";
        }
    }

    bool has_sys = false;
    bool has_think_hdr = false;
    if (msgs.is_array()) {
        for (const auto& m : msgs) {
            if (!m.is_object()) continue;
            std::string role = m.value("role", "user");
            if (role == "system" || role == "developer") {
                has_sys = true;
                if (extract_msg_text(m).find("Thinking effort level:") != std::string::npos) has_think_hdr = true;
            }
        }
    }
    if (!has_sys) {
        out += "<|message_system|><|content_text|>" + default_id + "<|end_message|>";
    }

    bool effort_emitted = has_think_hdr;
    bool sys_id_done = false;
    if (msgs.is_array()) {
        for (size_t idx = 0; idx < msgs.size(); ++idx) {
            const auto& m = msgs[idx];
            if (!m.is_object()) continue;
            std::string role = m.value("role", "user");
            if (!effort_emitted && role != "system" && role != "developer") {
                out += "<|message_system|><|content_text|>Thinking effort level: " + eff_str + "<|end_message|>";
                effort_emitted = true;
            }

            std::string content = extract_msg_text(m);
            if (role == "system" || role == "developer") {
                if (!sys_id_done) {
                    sys_id_done = true;
                    std::string trimmed = trim_ws(content);
                    std::string low = to_lower_str(trimmed);
                    if (trimmed.empty()) {
                        out += "<|message_system|><|content_text|>" + default_id + "<|end_message|>";
                    } else if (low.find("neutrino") == std::string::npos) {
                        out += "<|message_system|><|content_text|>" + default_id + "\n\n" + content + "<|end_message|>";
                    } else {
                        out += "<|message_system|><|content_text|>" + content + "<|end_message|>";
                    }
                } else {
                    out += "<|message_system|><|content_text|>" + content + "<|end_message|>";
                }
            } else if (role == "assistant") {
                std::string header = "<|message_model|>";
                std::string m_name = m.value("name", "");
                if (!m_name.empty()) header += m_name;

                std::string reasoning = m.value("reasoning_content", "");
                bool has_tc = (m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty());
                if (!reasoning.empty()) {
                    out += header + "<|content_thinking|>" + reasoning + "<|end_message|>";
                }
                if (!content.empty() || (!has_tc && reasoning.empty())) {
                    out += header + "<|content_text|>" + content + "<|end_message|>";
                }
                if (has_tc) {
                    for (const auto& tc : m["tool_calls"]) {
                        if (!tc.is_object()) continue;
                        const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                        std::string fn_name = fn.value("name", "");
                        if (fn_name.empty()) continue;
                        nlohmann::json args_obj = fn.contains("arguments") ? parse_json_object_or_empty(fn["arguments"]) : nlohmann::json::object();
                        out += "<|message_model|>" + fn_name + "<|content_invoke_tool_json|>{\"name\":" +
                               nlohmann::json(fn_name).dump() + ",\"args\":" + args_obj.dump() + "}<|end_message|>";
                    }
                }
                out += "<|content_model_end_sampling|>";
            } else if (role == "tool") {
                std::string tname = m.value("name", "");
                if (tname.empty() && m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                    std::string tcid = m["tool_call_id"].get<std::string>();
                    for (size_t pi = idx; pi-- > 0 && tname.empty();) {
                        const auto& prev = msgs[pi];
                        if (!prev.is_object() || prev.value("role", "") != "assistant") continue;
                        if (!prev.contains("tool_calls") || !prev["tool_calls"].is_array()) continue;
                        for (const auto& tc : prev["tool_calls"]) {
                            if (tc.is_object() && tc.value("id", "") == tcid) {
                                const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                                tname = fn.value("name", "");
                                if (!tname.empty()) break;
                            }
                        }
                    }
                }
                out += "<|message_tool|>" + tname + "<|content_text|>" + content + "<|end_message|>";
            } else {
                out += "<|message_user|><|content_text|>" + content + "<|end_message|>";
            }
        }
    }

    if (!effort_emitted) {
        out += "<|message_system|><|content_text|>Thinking effort level: " + eff_str + "<|end_message|>";
    }
    if (tool_loop_nudge) {
        out += "<|message_system|><|content_text|>Loop detected: you have repeated the same tool call pattern. Do not repeat identical or alternating tool calls. Summarize what you know so far or try a different approach.<|end_message|>";
    }
    if (tools_active && tool_choice_mode == "required") {
        out += "<|message_system|><|content_text|>You must respond by invoking one of the declared tools.<|end_message|>";
    } else if (tools_active && tool_choice_mode == "function" && !tool_choice_fn.empty()) {
        out += "<|message_system|><|content_text|>You must invoke the tool '" + tool_choice_fn + "'.<|end_message|>";
    }

    if (thinking_effort <= 0.0f && tools_active && tool_choice_mode == "function" && !tool_choice_fn.empty()) {
        out += "<|message_model|>" + tool_choice_fn + "<|content_invoke_tool_json|>";
    } else if (thinking_effort <= 0.0f && !tools_active) {
        out += "<|message_model|><|content_text|>";
    }
    return out;
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct ServeTurnParser {
    enum SecState { SEC_NONE, SEC_HEADER_NAME, SEC_THINKING, SEC_TEXT, SEC_TOOL_JSON, SEC_TOOL_TEXT };
    SecState state = SEC_NONE;
    bool raw_mode = false;
    bool allow_tools = false;
    std::string hdr_buf;
    std::string pending_tool_name;
    std::string tool_buf;
    std::string full_text;
    std::string full_reasoning;
    std::vector<ParsedToolCall> tool_calls;
    std::vector<std::pair<std::string, std::string>> call_seq;
    std::vector<std::string> stop_seqs;
    size_t max_stop_len = 0;
    std::string stop_pending;
    bool stopped_by_seq = false;
    bool stopped_by_loop = false;
    uint64_t req_id_num = 0;
    std::function<bool(const std::string&)> on_text;
    std::function<bool(const std::string&)> on_reasoning;
    std::function<bool(int, const ParsedToolCall&)> on_tool_call;

    void init(bool is_raw, bool tools_on, SecState init_state, const std::string& init_tool_name,
              const std::vector<std::string>& stops, uint64_t req_num = 0) {
        raw_mode = is_raw;
        allow_tools = tools_on;
        state = init_state;
        pending_tool_name = init_tool_name;
        stop_seqs = stops;
        req_id_num = req_num;
        max_stop_len = 0;
        for (const auto& s : stop_seqs) max_stop_len = std::max(max_stop_len, s.size());
    }

    bool emit_text_raw(const std::string& chunk) {
        if (chunk.empty()) return true;
        if (stop_seqs.empty()) {
            full_text += chunk;
            return on_text ? on_text(chunk) : true;
        }
        stop_pending += chunk;
        size_t best_pos = std::string::npos;
        for (const auto& stp : stop_seqs) {
            auto p = stop_pending.find(stp);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) best_pos = p;
        }
        if (best_pos != std::string::npos) {
            std::string pre = stop_pending.substr(0, best_pos);
            stop_pending.clear();
            stopped_by_seq = true;
            if (!pre.empty()) {
                full_text += pre;
                if (on_text && !on_text(pre)) return false;
            }
            return false;
        }
        size_t hold = (max_stop_len > 1) ? (max_stop_len - 1) : 0;
        if (stop_pending.size() > hold) {
            size_t emit_n = stop_pending.size() - hold;
            std::string emit = stop_pending.substr(0, emit_n);
            stop_pending.erase(0, emit_n);
            full_text += emit;
            if (on_text && !on_text(emit)) return false;
        }
        return true;
    }

    bool flush() {
        if (!hdr_buf.empty()) {
            std::string tmp = hdr_buf;
            hdr_buf.clear();
            if (!emit_text_raw(tmp)) return false;
        }
        if (!stop_pending.empty()) {
            std::string tmp = stop_pending;
            stop_pending.clear();
            full_text += tmp;
            if (on_text && !on_text(tmp)) return false;
        }
        if (state == SEC_TOOL_JSON && !tool_buf.empty()) {
            return finalize_tool_json();
        }
        return true;
    }

    bool finalize_tool_json() {
        std::string nm, args_str;
        if (repair_tool_call_json(tool_buf, pending_tool_name, nm, args_str)) {
            int idx = static_cast<int>(tool_calls.size());
            std::string call_id = (req_id_num > 0)
                ? ("call_n2_" + std::to_string(req_id_num) + "_" + std::to_string(idx + 1))
                : ("call_n2_" + std::to_string(idx + 1));
            ParsedToolCall tc{call_id, nm, args_str};
            tool_calls.push_back(tc);
            call_seq.emplace_back(nm, args_str);
            tool_buf.clear();
            pending_tool_name.clear();
            if (on_tool_call && !on_tool_call(idx, tc)) return false;
            if (detect_tool_call_seq_loop(call_seq)) {
                stopped_by_loop = true;
                return false;
            }
            return true;
        }
        tool_buf.clear();
        pending_tool_name.clear();
        return true;
    }

    bool feed(int tid, const std::string& piece) {
        if (raw_mode) {
            if (tid == 200006 || tid == 199999) return false;
            return emit_text_raw(piece);
        }
        if (tid == 200001) { // <|message_model|>
            state = SEC_HEADER_NAME;
            hdr_buf.clear();
            return true;
        }
        if (tid == 200008) { // <|content_thinking|>
            state = SEC_THINKING;
            hdr_buf.clear();
            return true;
        }
        if (tid == 200004) { // <|content_text|>
            state = SEC_TEXT;
            hdr_buf.clear();
            return true;
        }
        if (tid == 200049) { // <|content_invoke_tool_json|>
            pending_tool_name = trim_ws(hdr_buf);
            hdr_buf.clear();
            tool_buf.clear();
            state = SEC_TOOL_JSON;
            return true;
        }
        if (tid == 200057) { // <|content_invoke_tool_text|>
            pending_tool_name = trim_ws(hdr_buf);
            hdr_buf.clear();
            tool_buf.clear();
            state = SEC_TOOL_TEXT;
            return true;
        }
        if (tid == 200024) { // <|content_xml|>
            return true;
        }
        if (tid == 200010) { // <|end_message|>
            bool ok = true;
            if (state == SEC_TOOL_JSON) ok = finalize_tool_json();
            else if (state == SEC_TOOL_TEXT && !tool_buf.empty()) {
                nlohmann::json args = {{"input", tool_buf}};
                int idx = static_cast<int>(tool_calls.size());
                std::string call_id = (req_id_num > 0)
                    ? ("call_n2_" + std::to_string(req_id_num) + "_" + std::to_string(idx + 1))
                    : ("call_n2_" + std::to_string(idx + 1));
                ParsedToolCall tc{call_id, pending_tool_name.empty() ? "tool" : pending_tool_name, args.dump()};
                tool_calls.push_back(tc);
                call_seq.emplace_back(tc.name, tc.arguments);
                tool_buf.clear();
                pending_tool_name.clear();
                if (on_tool_call) ok = on_tool_call(idx, tc);
                if (ok && detect_tool_call_seq_loop(call_seq)) { stopped_by_loop = true; ok = false; }
            }
            state = SEC_NONE;
            hdr_buf.clear();
            return ok;
        }
        if (tid == 200006 || tid == 199999) {
            return false;
        }

        if (state == SEC_THINKING) {
            full_reasoning += piece;
            return on_reasoning ? on_reasoning(piece) : true;
        }
        if (state == SEC_TOOL_JSON || state == SEC_TOOL_TEXT) {
            tool_buf += piece;
            return true;
        }
        if (state == SEC_HEADER_NAME) {
            hdr_buf += piece;
            if (hdr_buf.size() > 64) {
                std::string tmp = hdr_buf;
                hdr_buf.clear();
                state = SEC_TEXT;
                return emit_text_raw(tmp);
            }
            return true;
        }
        // SEC_TEXT or SEC_NONE (if model starts speaking text directly)
        state = SEC_TEXT;
        return emit_text_raw(piece);
    }
};

static uint64_t hash_tokens_fnv64(const std::vector<int>& toks) {
    uint64_t h = 14695981039346656037ull;
    for (int t : toks) {
        uint32_t u = static_cast<uint32_t>(t);
        for (int b = 0; b < 4; ++b) {
            h ^= (u >> (b * 8)) & 0xFFu;
            h *= 1099511628211ull;
        }
    }
    return h;
}

struct ServePrefixCache {
    struct Entry {
        std::vector<int> toks;
        uint64_t hash64 = 0;
        uint64_t last_used = 0;
        size_t ram_bytes = 0;
        bool on_disk = false;
        std::string disk_path;
        std::vector<uint8_t> blob;
    };

    struct DiskHdr {
        char magic[8];
        uint32_t kv_mode;
        uint32_t use_draft;
        uint32_t n_toks;
        uint32_t pad;
        uint64_t hash64;
        uint64_t payload_bytes;
        uint64_t reserved;
    };

    size_t max_ram_bytes = 0;
    size_t ram_used = 0;
    uint64_t tick = 0;
    std::string disk_dir;
    int kv_mode = 0;
    bool use_draft = false;
    std::vector<Entry> entries;
    std::vector<int> rb_toks;
    std::vector<uint8_t> rb_blob;

    void clear_rollback() {
        rb_toks.clear();
        std::vector<uint8_t>().swap(rb_blob);
    }

    size_t calc_local_bytes(int n_toks, bool gpu_backend) const {
        size_t sz = 0;
        for (int p = 0; p < 48; ++p) {
            if (!is_local_cache_pass(p)) continue;
            sz += 2ull * kv_pass_main_bytes(n_toks, p);
            sz += 2ull * kv_pass_sc_bytes(n_toks, p);
        }
        sz += 2ull * (48ull * KV_DIM * 4 * sizeof(float));
        sz += 2ull * (48ull * HIDDEN * 4 * sizeof(float));
        if (use_draft) {
            size_t esz = gpu_backend ? sizeof(uint16_t) : sizeof(float);
            for (int li = 0; li < DRAFT_LAYERS; ++li) {
                int dcnt = std::min(n_toks, DRAFT_WIN[li]);
                sz += 2ull * static_cast<size_t>(dcnt) * KV_DIM * esz;
                sz += DRAFT_WIN[li];
            }
            sz += 4ull * HIDDEN * sizeof(float);
            sz += static_cast<size_t>(HIDDEN) * sizeof(float);
        }
        return sz;
    }

    void save_local_rollback(
        const std::vector<int>& toks, bool use_gpu,
        cuda_dyn::CudaCtx& cu, GpuState& st, GpuDraft& gd, n2_cpu::CpuEngine& cpu_eng
    ) {
        if (toks.empty()) return;
        int n_toks = static_cast<int>(toks.size());
        rb_toks = toks;
        rb_blob.resize(calc_local_bytes(n_toks, use_gpu));
        uint8_t* dst = rb_blob.data();
        auto put_mem = [&](const void* src, size_t n) {
            if (n > 0) { std::memcpy(dst, src, n); dst += n; }
        };
        if (use_gpu) {
            for (int p = 0; p < 48; ++p) {
                if (!is_local_cache_pass(p)) continue;
                size_t mb = kv_pass_main_bytes(n_toks, p);
                size_t sb = kv_pass_sc_bytes(n_toks, p);
                cu.d2h_async(dst, st.k_cache[p], mb); dst += mb;
                cu.d2h_async(dst, st.v_cache[p], mb); dst += mb;
                if (sb > 0) {
                    cu.d2h_async(dst, st.k_scale[p], sb); dst += sb;
                    cu.d2h_async(dst, st.v_scale[p], sb); dst += sb;
                }
            }
            cu.d2h_async(dst, st.conv_k, st.conv_kv_sz); dst += st.conv_kv_sz;
            cu.d2h_async(dst, st.conv_v, st.conv_kv_sz); dst += st.conv_kv_sz;
            cu.d2h_async(dst, st.conv_pa, st.conv_h_sz); dst += st.conv_h_sz;
            cu.d2h_async(dst, st.conv_pm, st.conv_h_sz); dst += st.conv_h_sz;
            if (use_draft) {
                for (int li = 0; li < DRAFT_LAYERS; ++li) {
                    int dcnt = std::min(n_toks, DRAFT_WIN[li]);
                    size_t kb = static_cast<size_t>(dcnt) * KV_DIM * sizeof(uint16_t);
                    cu.d2h_async(dst, gd.ck[li], kb); dst += kb;
                    cu.d2h_async(dst, gd.cv[li], kb); dst += kb;
                    cu.d2h_async(dst, gd.valid[li], DRAFT_WIN[li]); dst += DRAFT_WIN[li];
                }
                cu.d2h_async(dst, gd.last_tap, 4ull * HIDDEN * sizeof(float)); dst += 4ull * HIDDEN * sizeof(float);
                cu.d2h_async(dst, gd.a_prev, static_cast<size_t>(HIDDEN) * sizeof(float)); dst += static_cast<size_t>(HIDDEN) * sizeof(float);
            }
            cu.sync();
        } else {
            for (int p = 0; p < 48; ++p) {
                if (!is_local_cache_pass(p)) continue;
                size_t tok_off = cpu_eng.st.pass_tok_off[p];
                size_t mb = kv_pass_main_bytes(n_toks, p);
                size_t sb = kv_pass_sc_bytes(n_toks, p);
                if (kv_mode == 1) {
                    put_mem(cpu_eng.st.k_q4.data() + tok_off * (KV_DIM / 2), mb);
                    put_mem(cpu_eng.st.v_q4.data() + tok_off * (KV_DIM / 2), mb);
                    put_mem(cpu_eng.st.k_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                    put_mem(cpu_eng.st.v_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                } else if (kv_mode == 2) {
                    put_mem(cpu_eng.st.k_q8.data() + tok_off * KV_DIM, mb);
                    put_mem(cpu_eng.st.v_q8.data() + tok_off * KV_DIM, mb);
                    put_mem(cpu_eng.st.k_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                    put_mem(cpu_eng.st.v_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                } else {
                    put_mem(cpu_eng.st.k_f16.data() + tok_off * KV_DIM, mb);
                    put_mem(cpu_eng.st.v_f16.data() + tok_off * KV_DIM, mb);
                }
            }
            put_mem(cpu_eng.st.conv_k.data(), cpu_eng.st.conv_k.size() * sizeof(float));
            put_mem(cpu_eng.st.conv_v.data(), cpu_eng.st.conv_v.size() * sizeof(float));
            put_mem(cpu_eng.st.conv_pa.data(), cpu_eng.st.conv_pa.size() * sizeof(float));
            put_mem(cpu_eng.st.conv_pm.data(), cpu_eng.st.conv_pm.size() * sizeof(float));
            if (use_draft) {
                for (int li = 0; li < DRAFT_LAYERS; ++li) {
                    int dcnt = std::min(n_toks, DRAFT_WIN[li]);
                    size_t kb = static_cast<size_t>(dcnt) * KV_DIM * sizeof(float);
                    put_mem(cpu_eng.draft.ck[li].data(), kb);
                    put_mem(cpu_eng.draft.cv[li].data(), kb);
                    put_mem(cpu_eng.draft.ctx_valid[li].data(), DRAFT_WIN[li]);
                }
                put_mem(cpu_eng.draft.last_tap.data(), 4ull * HIDDEN * sizeof(float));
                put_mem(cpu_eng.draft.a_prev.data(), static_cast<size_t>(HIDDEN) * sizeof(float));
            }
        }
    }

    void restore_local_rollback(
        int n_toks, bool use_gpu,
        cuda_dyn::CudaCtx& cu, GpuState& st, GpuDraft& gd, n2_cpu::CpuEngine& cpu_eng
    ) const {
        const uint8_t* src = rb_blob.data();
        auto get_mem = [&](void* dst, size_t n) {
            if (n > 0) { std::memcpy(dst, src, n); src += n; }
        };
        if (use_gpu) {
            for (int p = 0; p < 48; ++p) {
                if (!is_local_cache_pass(p)) continue;
                size_t mb = kv_pass_main_bytes(n_toks, p);
                size_t sb = kv_pass_sc_bytes(n_toks, p);
                cu.h2d_async(st.k_cache[p], src, mb); src += mb;
                cu.h2d_async(st.v_cache[p], src, mb); src += mb;
                if (sb > 0) {
                    cu.h2d_async(st.k_scale[p], src, sb); src += sb;
                    cu.h2d_async(st.v_scale[p], src, sb); src += sb;
                }
            }
            cu.h2d_async(st.conv_k, src, st.conv_kv_sz); src += st.conv_kv_sz;
            cu.h2d_async(st.conv_v, src, st.conv_kv_sz); src += st.conv_kv_sz;
            cu.h2d_async(st.conv_pa, src, st.conv_h_sz); src += st.conv_h_sz;
            cu.h2d_async(st.conv_pm, src, st.conv_h_sz); src += st.conv_h_sz;
            if (use_draft) {
                for (int li = 0; li < DRAFT_LAYERS; ++li) {
                    int dcnt = std::min(n_toks, DRAFT_WIN[li]);
                    size_t kb = static_cast<size_t>(dcnt) * KV_DIM * sizeof(uint16_t);
                    cu.h2d_async(gd.ck[li], src, kb); src += kb;
                    cu.h2d_async(gd.cv[li], src, kb); src += kb;
                    cu.h2d_async(gd.valid[li], src, DRAFT_WIN[li]); src += DRAFT_WIN[li];
                }
                cu.h2d_async(gd.last_tap, src, 4ull * HIDDEN * sizeof(float)); src += 4ull * HIDDEN * sizeof(float);
                cu.h2d_async(gd.a_prev, src, static_cast<size_t>(HIDDEN) * sizeof(float)); src += static_cast<size_t>(HIDDEN) * sizeof(float);
            }
            cu.sync();
        } else {
            for (int p = 0; p < 48; ++p) {
                if (!is_local_cache_pass(p)) continue;
                size_t tok_off = cpu_eng.st.pass_tok_off[p];
                size_t mb = kv_pass_main_bytes(n_toks, p);
                size_t sb = kv_pass_sc_bytes(n_toks, p);
                if (kv_mode == 1) {
                    get_mem(cpu_eng.st.k_q4.data() + tok_off * (KV_DIM / 2), mb);
                    get_mem(cpu_eng.st.v_q4.data() + tok_off * (KV_DIM / 2), mb);
                    get_mem(cpu_eng.st.k_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                    get_mem(cpu_eng.st.v_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                } else if (kv_mode == 2) {
                    get_mem(cpu_eng.st.k_q8.data() + tok_off * KV_DIM, mb);
                    get_mem(cpu_eng.st.v_q8.data() + tok_off * KV_DIM, mb);
                    get_mem(cpu_eng.st.k_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                    get_mem(cpu_eng.st.v_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                } else {
                    get_mem(cpu_eng.st.k_f16.data() + tok_off * KV_DIM, mb);
                    get_mem(cpu_eng.st.v_f16.data() + tok_off * KV_DIM, mb);
                }
            }
            get_mem(cpu_eng.st.conv_k.data(), cpu_eng.st.conv_k.size() * sizeof(float));
            get_mem(cpu_eng.st.conv_v.data(), cpu_eng.st.conv_v.size() * sizeof(float));
            get_mem(cpu_eng.st.conv_pa.data(), cpu_eng.st.conv_pa.size() * sizeof(float));
            get_mem(cpu_eng.st.conv_pm.data(), cpu_eng.st.conv_pm.size() * sizeof(float));
            if (use_draft) {
                for (int li = 0; li < DRAFT_LAYERS; ++li) {
                    int dcnt = std::min(n_toks, DRAFT_WIN[li]);
                    size_t kb = static_cast<size_t>(dcnt) * KV_DIM * sizeof(float);
                    get_mem(cpu_eng.draft.ck[li].data(), kb);
                    get_mem(cpu_eng.draft.cv[li].data(), kb);
                    get_mem(cpu_eng.draft.ctx_valid[li].data(), DRAFT_WIN[li]);
                }
                get_mem(cpu_eng.draft.last_tap.data(), 4ull * HIDDEN * sizeof(float));
                get_mem(cpu_eng.draft.a_prev.data(), static_cast<size_t>(HIDDEN) * sizeof(float));
            }
        }
    }

    void init(int cache_mb, const std::string& dir, int kv_m, bool draft_on) {
        max_ram_bytes = (cache_mb > 0) ? (static_cast<size_t>(cache_mb) * 1048576ull) : 0;
        disk_dir = dir;
        if (!disk_dir.empty()) ensure_dir_exists(disk_dir);
        kv_mode = kv_m;
        use_draft = draft_on;
        ram_used = 0;
        entries.clear();
        clear_rollback();
    }

    size_t kv_pass_main_bytes(int n_toks, int p) const {
        int cnt = is_local_cache_pass(p) ? std::min(n_toks, SLIDING_WINDOW) : n_toks;
        if (kv_mode == 1) return static_cast<size_t>(cnt) * (KV_DIM / 2);
        if (kv_mode == 2) return static_cast<size_t>(cnt) * KV_DIM;
        return static_cast<size_t>(cnt) * KV_DIM * sizeof(uint16_t);
    }

    size_t kv_pass_sc_bytes(int n_toks, int p) const {
        if (kv_mode == 0) return 0;
        int cnt = is_local_cache_pass(p) ? std::min(n_toks, SLIDING_WINDOW) : n_toks;
        return static_cast<size_t>(cnt) * N_KV_HEADS * 4 * sizeof(uint16_t);
    }

    size_t calc_payload_bytes(int n_toks, bool gpu_backend) const {
        size_t sz = 0;
        for (int p = 0; p < 48; ++p) {
            sz += 2ull * kv_pass_main_bytes(n_toks, p);
            sz += 2ull * kv_pass_sc_bytes(n_toks, p);
        }
        sz += 2ull * (48ull * KV_DIM * 4 * sizeof(float));
        sz += 2ull * (48ull * HIDDEN * 4 * sizeof(float));
        if (use_draft) {
            size_t esz = gpu_backend ? sizeof(uint16_t) : sizeof(float);
            for (int li = 0; li < DRAFT_LAYERS; ++li) {
                int dcnt = std::min(n_toks, DRAFT_WIN[li]);
                sz += 2ull * static_cast<size_t>(dcnt) * KV_DIM * esz;
                sz += DRAFT_WIN[li];
            }
            sz += 4ull * HIDDEN * sizeof(float);
            sz += static_cast<size_t>(HIDDEN) * sizeof(float);
        }
        return sz;
    }

    void capture_blob(
        const std::vector<int>& toks, bool use_gpu,
        cuda_dyn::CudaCtx& cu, GpuState& st, GpuDraft& gd,
        n2_cpu::CpuEngine& cpu_eng, std::vector<uint8_t>& out
    ) const {
        int n_toks = static_cast<int>(toks.size());
        size_t psz = calc_payload_bytes(n_toks, use_gpu);
        out.resize(psz);
        uint8_t* dst = out.data();
        auto put_mem = [&](const void* src, size_t n) {
            if (n > 0) { std::memcpy(dst, src, n); dst += n; }
        };
        if (use_gpu) {
            for (int p = 0; p < 48; ++p) {
                size_t mb = kv_pass_main_bytes(n_toks, p);
                size_t sb = kv_pass_sc_bytes(n_toks, p);
                cu.d2h_async(dst, st.k_cache[p], mb); dst += mb;
                cu.d2h_async(dst, st.v_cache[p], mb); dst += mb;
                if (sb > 0) {
                    cu.d2h_async(dst, st.k_scale[p], sb); dst += sb;
                    cu.d2h_async(dst, st.v_scale[p], sb); dst += sb;
                }
            }
            cu.d2h_async(dst, st.conv_k, st.conv_kv_sz); dst += st.conv_kv_sz;
            cu.d2h_async(dst, st.conv_v, st.conv_kv_sz); dst += st.conv_kv_sz;
            cu.d2h_async(dst, st.conv_pa, st.conv_h_sz); dst += st.conv_h_sz;
            cu.d2h_async(dst, st.conv_pm, st.conv_h_sz); dst += st.conv_h_sz;
            if (use_draft) {
                for (int li = 0; li < DRAFT_LAYERS; ++li) {
                    int dcnt = std::min(n_toks, DRAFT_WIN[li]);
                    size_t kb = static_cast<size_t>(dcnt) * KV_DIM * sizeof(uint16_t);
                    cu.d2h_async(dst, gd.ck[li], kb); dst += kb;
                    cu.d2h_async(dst, gd.cv[li], kb); dst += kb;
                    cu.d2h_async(dst, gd.valid[li], DRAFT_WIN[li]); dst += DRAFT_WIN[li];
                }
                cu.d2h_async(dst, gd.last_tap, 4ull * HIDDEN * sizeof(float)); dst += 4ull * HIDDEN * sizeof(float);
                cu.d2h_async(dst, gd.a_prev, static_cast<size_t>(HIDDEN) * sizeof(float)); dst += static_cast<size_t>(HIDDEN) * sizeof(float);
            }
            cu.sync();
        } else {
            for (int p = 0; p < 48; ++p) {
                int cnt = is_local_cache_pass(p) ? std::min(n_toks, SLIDING_WINDOW) : n_toks;
                size_t tok_off = cpu_eng.st.pass_tok_off[p];
                size_t mb = kv_pass_main_bytes(n_toks, p);
                size_t sb = kv_pass_sc_bytes(n_toks, p);
                if (kv_mode == 1) {
                    put_mem(cpu_eng.st.k_q4.data() + tok_off * (KV_DIM / 2), mb);
                    put_mem(cpu_eng.st.v_q4.data() + tok_off * (KV_DIM / 2), mb);
                    put_mem(cpu_eng.st.k_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                    put_mem(cpu_eng.st.v_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                } else if (kv_mode == 2) {
                    put_mem(cpu_eng.st.k_q8.data() + tok_off * KV_DIM, mb);
                    put_mem(cpu_eng.st.v_q8.data() + tok_off * KV_DIM, mb);
                    put_mem(cpu_eng.st.k_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                    put_mem(cpu_eng.st.v_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                } else {
                    (void)cnt;
                    put_mem(cpu_eng.st.k_f16.data() + tok_off * KV_DIM, mb);
                    put_mem(cpu_eng.st.v_f16.data() + tok_off * KV_DIM, mb);
                }
            }
            put_mem(cpu_eng.st.conv_k.data(), cpu_eng.st.conv_k.size() * sizeof(float));
            put_mem(cpu_eng.st.conv_v.data(), cpu_eng.st.conv_v.size() * sizeof(float));
            put_mem(cpu_eng.st.conv_pa.data(), cpu_eng.st.conv_pa.size() * sizeof(float));
            put_mem(cpu_eng.st.conv_pm.data(), cpu_eng.st.conv_pm.size() * sizeof(float));
            if (use_draft) {
                for (int li = 0; li < DRAFT_LAYERS; ++li) {
                    int dcnt = std::min(n_toks, DRAFT_WIN[li]);
                    size_t kb = static_cast<size_t>(dcnt) * KV_DIM * sizeof(float);
                    put_mem(cpu_eng.draft.ck[li].data(), kb);
                    put_mem(cpu_eng.draft.cv[li].data(), kb);
                    put_mem(cpu_eng.draft.ctx_valid[li].data(), DRAFT_WIN[li]);
                }
                put_mem(cpu_eng.draft.last_tap.data(), 4ull * HIDDEN * sizeof(float));
                put_mem(cpu_eng.draft.a_prev.data(), static_cast<size_t>(HIDDEN) * sizeof(float));
            }
        }
    }

    void restore_blob(
        int n_toks, const std::vector<uint8_t>& blob, bool use_gpu,
        cuda_dyn::CudaCtx& cu, GpuState& st, GpuDraft& gd, n2_cpu::CpuEngine& cpu_eng
    ) const {
        const uint8_t* src = blob.data();
        auto get_mem = [&](void* dst, size_t n) {
            if (n > 0) { std::memcpy(dst, src, n); src += n; }
        };
        if (use_gpu) {
            for (int p = 0; p < 48; ++p) {
                size_t mb = kv_pass_main_bytes(n_toks, p);
                size_t sb = kv_pass_sc_bytes(n_toks, p);
                cu.h2d_async(st.k_cache[p], src, mb); src += mb;
                cu.h2d_async(st.v_cache[p], src, mb); src += mb;
                if (sb > 0) {
                    cu.h2d_async(st.k_scale[p], src, sb); src += sb;
                    cu.h2d_async(st.v_scale[p], src, sb); src += sb;
                }
            }
            cu.h2d_async(st.conv_k, src, st.conv_kv_sz); src += st.conv_kv_sz;
            cu.h2d_async(st.conv_v, src, st.conv_kv_sz); src += st.conv_kv_sz;
            cu.h2d_async(st.conv_pa, src, st.conv_h_sz); src += st.conv_h_sz;
            cu.h2d_async(st.conv_pm, src, st.conv_h_sz); src += st.conv_h_sz;
            if (use_draft) {
                for (int li = 0; li < DRAFT_LAYERS; ++li) {
                    int dcnt = std::min(n_toks, DRAFT_WIN[li]);
                    size_t kb = static_cast<size_t>(dcnt) * KV_DIM * sizeof(uint16_t);
                    cu.h2d_async(gd.ck[li], src, kb); src += kb;
                    cu.h2d_async(gd.cv[li], src, kb); src += kb;
                    cu.h2d_async(gd.valid[li], src, DRAFT_WIN[li]); src += DRAFT_WIN[li];
                }
                cu.h2d_async(gd.last_tap, src, 4ull * HIDDEN * sizeof(float)); src += 4ull * HIDDEN * sizeof(float);
                cu.h2d_async(gd.a_prev, src, static_cast<size_t>(HIDDEN) * sizeof(float)); src += static_cast<size_t>(HIDDEN) * sizeof(float);
            }
            cu.sync();
        } else {
            for (int p = 0; p < 48; ++p) {
                size_t tok_off = cpu_eng.st.pass_tok_off[p];
                size_t mb = kv_pass_main_bytes(n_toks, p);
                size_t sb = kv_pass_sc_bytes(n_toks, p);
                if (kv_mode == 1) {
                    get_mem(cpu_eng.st.k_q4.data() + tok_off * (KV_DIM / 2), mb);
                    get_mem(cpu_eng.st.v_q4.data() + tok_off * (KV_DIM / 2), mb);
                    get_mem(cpu_eng.st.k_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                    get_mem(cpu_eng.st.v_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                } else if (kv_mode == 2) {
                    get_mem(cpu_eng.st.k_q8.data() + tok_off * KV_DIM, mb);
                    get_mem(cpu_eng.st.v_q8.data() + tok_off * KV_DIM, mb);
                    get_mem(cpu_eng.st.k_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                    get_mem(cpu_eng.st.v_sc.data() + tok_off * N_KV_HEADS * 4, sb);
                } else {
                    get_mem(cpu_eng.st.k_f16.data() + tok_off * KV_DIM, mb);
                    get_mem(cpu_eng.st.v_f16.data() + tok_off * KV_DIM, mb);
                }
            }
            get_mem(cpu_eng.st.conv_k.data(), cpu_eng.st.conv_k.size() * sizeof(float));
            get_mem(cpu_eng.st.conv_v.data(), cpu_eng.st.conv_v.size() * sizeof(float));
            get_mem(cpu_eng.st.conv_pa.data(), cpu_eng.st.conv_pa.size() * sizeof(float));
            get_mem(cpu_eng.st.conv_pm.data(), cpu_eng.st.conv_pm.size() * sizeof(float));
            if (use_draft) {
                for (int li = 0; li < DRAFT_LAYERS; ++li) {
                    int dcnt = std::min(n_toks, DRAFT_WIN[li]);
                    size_t kb = static_cast<size_t>(dcnt) * KV_DIM * sizeof(float);
                    get_mem(cpu_eng.draft.ck[li].data(), kb);
                    get_mem(cpu_eng.draft.cv[li].data(), kb);
                    get_mem(cpu_eng.draft.ctx_valid[li].data(), DRAFT_WIN[li]);
                }
                get_mem(cpu_eng.draft.last_tap.data(), 4ull * HIDDEN * sizeof(float));
                get_mem(cpu_eng.draft.a_prev.data(), static_cast<size_t>(HIDDEN) * sizeof(float));
            }
        }
    }

    bool write_disk(Entry& e) const {
        if (disk_dir.empty() || e.blob.empty()) return false;
        char fn[96];
        std::snprintf(fn, sizeof(fn), "/cache_%016llx_%zu.n2kv", static_cast<unsigned long long>(e.hash64), e.toks.size());
        std::string path = disk_dir + fn;
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        DiskHdr h{};
        std::memcpy(h.magic, "N2KV0001", 8);
        h.kv_mode = static_cast<uint32_t>(kv_mode);
        h.use_draft = use_draft ? 1u : 0u;
        h.n_toks = static_cast<uint32_t>(e.toks.size());
        h.hash64 = e.hash64;
        h.payload_bytes = static_cast<uint64_t>(e.blob.size());
        bool ok = (std::fwrite(&h, 1, sizeof(h), f) == sizeof(h)) &&
                  (std::fwrite(e.toks.data(), sizeof(int), e.toks.size(), f) == e.toks.size()) &&
                  (std::fwrite(e.blob.data(), 1, e.blob.size(), f) == e.blob.size());
        std::fclose(f);
        if (ok) {
            e.disk_path = path;
            e.on_disk = true;
        }
        return ok;
    }

    bool read_disk(Entry& e, bool gpu_backend) const {
        if (!e.on_disk || e.disk_path.empty()) return false;
        std::FILE* f = std::fopen(e.disk_path.c_str(), "rb");
        if (!f) return false;
        DiskHdr h{};
        bool ok = (std::fread(&h, 1, sizeof(h), f) == sizeof(h)) &&
                  (std::memcmp(h.magic, "N2KV0001", 8) == 0) &&
                  (h.kv_mode == static_cast<uint32_t>(kv_mode)) &&
                  (h.use_draft == (use_draft ? 1u : 0u)) &&
                  (h.n_toks == static_cast<uint32_t>(e.toks.size())) &&
                  (h.payload_bytes == static_cast<uint64_t>(calc_payload_bytes(static_cast<int>(h.n_toks), gpu_backend)));
        if (ok) {
            std::vector<int> file_toks(h.n_toks);
            ok = (std::fread(file_toks.data(), sizeof(int), h.n_toks, f) == h.n_toks) && (file_toks == e.toks);
            if (ok) {
                e.blob.resize(static_cast<size_t>(h.payload_bytes));
                ok = (std::fread(e.blob.data(), 1, e.blob.size(), f) == e.blob.size());
            }
        }
        std::fclose(f);
        if (!ok) e.blob.clear();
        return ok;
    }

    void evict_for(size_t need_bytes, size_t skip_idx = static_cast<size_t>(-1)) {
        while (ram_used + need_bytes > max_ram_bytes) {
            size_t victim = static_cast<size_t>(-1);
            uint64_t oldest = UINT64_MAX;
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i == skip_idx || entries[i].blob.empty()) continue;
                if (entries[i].last_used < oldest) {
                    oldest = entries[i].last_used;
                    victim = i;
                }
            }
            if (victim == static_cast<size_t>(-1)) break;
            Entry& ve = entries[victim];
            if (!disk_dir.empty()) {
                if (write_disk(ve)) {
                    ram_used -= ve.ram_bytes;
                    std::vector<uint8_t>().swap(ve.blob);
                    ve.ram_bytes = 0;
                    continue;
                }
            }
            ram_used -= ve.ram_bytes;
            entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(victim));
            if (skip_idx != static_cast<size_t>(-1) && victim < skip_idx) --skip_idx;
        }
    }

    void save_snapshot(
        const std::vector<int>& toks, bool use_gpu,
        cuda_dyn::CudaCtx& cu, GpuState& st, GpuDraft& gd, n2_cpu::CpuEngine& cpu_eng
    ) {
        if (toks.empty() || (max_ram_bytes == 0 && disk_dir.empty())) return;
        uint64_t h = hash_tokens_fnv64(toks);
        for (auto& e : entries) {
            if (e.hash64 == h && e.toks == toks) {
                e.last_used = ++tick;
                return;
            }
        }
        // Prune superseded strict-prefix entries on the same conversation lineage
        for (size_t i = entries.size(); i > 0; --i) {
            auto& e = entries[i - 1];
            if (e.toks.size() < toks.size() && std::equal(e.toks.begin(), e.toks.end(), toks.begin())) {
                ram_used -= e.ram_bytes;
                if (e.on_disk && !e.disk_path.empty()) std::remove(e.disk_path.c_str());
                entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i - 1));
            }
        }
        Entry ne;
        ne.toks = toks;
        ne.hash64 = h;
        ne.last_used = ++tick;
        capture_blob(toks, use_gpu, cu, st, gd, cpu_eng, ne.blob);
        ne.ram_bytes = ne.blob.size();
        if (ne.ram_bytes > max_ram_bytes) {
            if (!disk_dir.empty() && write_disk(ne)) {
                std::vector<uint8_t>().swap(ne.blob);
                ne.ram_bytes = 0;
                entries.push_back(std::move(ne));
            }
            return;
        }
        evict_for(ne.ram_bytes);
        ram_used += ne.ram_bytes;
        entries.push_back(std::move(ne));
    }

    int find_and_restore(
        const std::vector<int>& p_ids, bool use_gpu,
        cuda_dyn::CudaCtx& cu, GpuState& st, GpuDraft& gd, n2_cpu::CpuEngine& cpu_eng,
        std::vector<int>& srv_cached_toks, bool& from_disk_out, bool& from_rollback_out, bool keep_rollback = false
    ) {
        from_disk_out = false;
        from_rollback_out = false;
        if (!srv_cached_toks.empty() && p_ids.size() > srv_cached_toks.size() &&
            std::equal(srv_cached_toks.begin(), srv_cached_toks.end(), p_ids.begin())) {
            if (!keep_rollback && !rb_toks.empty()) clear_rollback();
            return static_cast<int>(srv_cached_toks.size());
        }
        if (!rb_toks.empty() &&
            srv_cached_toks.size() >= rb_toks.size() &&
            std::equal(rb_toks.begin(), rb_toks.end(), srv_cached_toks.begin()) &&
            p_ids.size() > rb_toks.size() &&
            std::equal(rb_toks.begin(), rb_toks.end(), p_ids.begin())) {
            restore_local_rollback(static_cast<int>(rb_toks.size()), use_gpu, cu, st, gd, cpu_eng);
            srv_cached_toks = rb_toks;
            from_rollback_out = true;
            if (!keep_rollback) clear_rollback();
            return static_cast<int>(srv_cached_toks.size());
        }
        if (!rb_toks.empty()) clear_rollback();
        size_t best_idx = static_cast<size_t>(-1);
        size_t best_len = 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (e.toks.size() >= p_ids.size() || e.toks.size() <= best_len) continue;
            if (std::equal(e.toks.begin(), e.toks.end(), p_ids.begin())) {
                best_idx = i;
                best_len = e.toks.size();
            }
        }
        if (best_idx == static_cast<size_t>(-1)) return -1;

        Entry& be = entries[best_idx];
        be.last_used = ++tick;
        if (be.blob.empty()) {
            if (!read_disk(be, use_gpu)) {
                entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(best_idx));
                return -1;
            }
            from_disk_out = true;
            be.ram_bytes = be.blob.size();
            if (be.ram_bytes <= max_ram_bytes) {
                evict_for(be.ram_bytes, best_idx);
                ram_used += be.ram_bytes;
            }
        }
        restore_blob(static_cast<int>(be.toks.size()), be.blob, use_gpu, cu, st, gd, cpu_eng);
        srv_cached_toks = be.toks;
        if (be.ram_bytes > max_ram_bytes) {
            std::vector<uint8_t>().swap(be.blob);
            be.ram_bytes = 0;
        }
        return static_cast<int>(be.toks.size());
    }
};

#ifdef _WIN32
using sock_t = SOCKET;
static constexpr sock_t BAD_SOCK = INVALID_SOCKET;
static void sock_close(sock_t s) { closesocket(s); }
#else
using sock_t = int;
static constexpr sock_t BAD_SOCK = -1;
static void sock_close(sock_t s) { close(s); }
#endif

static bool send_all(sock_t s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int n = send(s, data + sent, static_cast<int>(len - sent), 0);
#else
        ssize_t n = send(s, data + sent, len - sent, 0);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static bool send_str(sock_t s, const std::string& str) {
    return send_all(s, str.data(), str.size());
}

static bool read_cli_line(std::string& out) {
    out.clear();
#ifdef _WIN32
    HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (hIn != INVALID_HANDLE_VALUE && hIn != nullptr && GetConsoleMode(hIn, &mode)) {
        SetConsoleMode(hIn, mode | ENABLE_PROCESSED_INPUT | ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT);
        std::wstring wbuf(4096, L'\0');
        DWORD nread = 0;
        if (!ReadConsoleW(hIn, &wbuf[0], static_cast<DWORD>(wbuf.size() - 1), &nread, nullptr) || nread == 0) {
            return false;
        }
        wbuf.resize(nread);
        while (!wbuf.empty() && (wbuf.back() == L'\r' || wbuf.back() == L'\n')) wbuf.pop_back();
        if (!wbuf.empty()) {
            int need = WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), static_cast<int>(wbuf.size()), nullptr, 0, nullptr, nullptr);
            if (need > 0) {
                out.resize(static_cast<size_t>(need));
                WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), static_cast<int>(wbuf.size()), &out[0], need, nullptr, nullptr);
            }
        }
        return true;
    }
#endif
    char buf[8192];
    if (!std::fgets(buf, sizeof(buf), stdin)) return false;
    out = buf;
    while (!out.empty() && (out.back() == '\r' || out.back() == '\n')) out.pop_back();
    return true;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::string exe_path = argc > 0 ? argv[0] : "";
    std::string exe_dir;
    auto slash = exe_path.find_last_of("/\\");
    if (slash != std::string::npos) exe_dir = exe_path.substr(0, slash);

    std::string wpath, tpath, dpath, prompt_file, host = "127.0.0.1";
    std::string prompt;
    bool has_prompt = false, raw_mode = false, profile = false, cli_mode = false, serve_mode = false, max_seq_set = false;
    bool force_cpu = false, force_gpu = false, no_spec = false, kv_auto = false, tokenize_only = false, dry_run = false;
    int num_threads = 0;
    int cpu_cache_mb = 1024;
    int max_tokens = -1;
    int draft_k = 4;
    float draft_p_min = 0.4f;
    int prefill_chunk = 256;
    bool prefill_chunk_set = false;
    int max_seq = 512;
    int port = 8080;
    int serve_cache_mb = 512;
    std::string prefix_cache_dir;
    bool debug_log = false;
    std::string debug_log_path;
    float thinking_effort = 0.0f;
    int thinking_budget_arg = -1; // -1 = auto, 0 = unlimited
    int kv_mode = 0; // 0=fp16, 1=q4, 2=q8
    SampleParams def_sp;

    std::vector<std::string> pos_args;
    for (int a = 1; a < argc; ++a) {
        std::string arg = argv[a];
        if (a == 1 && arg == "serve") { serve_mode = true; continue; }
        if (a == 1 && arg == "chat") { cli_mode = true; continue; }
        if (arg == "-h" || arg == "--help") {
            std::printf(
                "Usage:\n"
                "  %s                              Start interactive CLI (GPU default, auto CPU fallback)\n"
                "  %s --cli | chat                 Interactive multi-turn CLI chat\n"
                "  %s --serve | serve [--host H] [--port P]  OpenAI-compatible HTTP server\n"
                "  %s <weights> <tokenizer> [prompt] [max_tokens] [draft.weights] [options]\n\n"
                "Options:\n"
                "  --backend MODE          Execution backend: auto (default), cuda|gpu|native, or cpu\n"
                "  --cpu                   Alias for --backend cpu (skip CUDA probing)\n"
                "  --cpu-cache-mb N        CPU hot-expert int8 cache MiB (default: 1024, 0=off)\n"
                "  --threads N             OpenMP thread count for CPU backend\n"
                "  --model PATH            Path to neutrino-2-server.weights\n"
                "  --tokenizer PATH        Path to tokenizer.json\n"
                "  --draft PATH            Path to neutrino-2-draft-server.weights\n"
                "  --no-spec               Disable speculative decoding (do not load draft even if provided)\n"
                "  --prompt TEXT           One-shot prompt\n"
                "  --prompt-file PATH      Read one-shot prompt from file\n"
                "  --max-tokens N          Max tokens to generate (default: 128 one-shot, 512 cli/serve)\n"
                "  --max-seq N             Max sequence context (supports k/K suffix, e.g. 16k, 128k)\n"
                "  --max-context N         Alias for --max-seq\n"
                "  --ctx N                 Alias for --max-seq\n"
                "  --prefill-chunk N       Prefill batch size 1..1024 (default: auto)\n"
                "  --draft-k N             Speculative draft steps (default: 4)\n"
                "  --draft-p-min F         Draft confidence early-stop threshold (default: 0.4, 0=off)\n"
                "  --temp F                Sampling temperature (default: 0 = greedy)\n"
                "  --temperature F         Alias for --temp\n"
                "  --top-p F               Nucleus top-p (default: 0.95)\n"
                "  --min-p F               Min-p threshold (default: 0.05)\n"
                "  --repeat-penalty F      Repetition penalty (default: 1.0 = off)\n"
                "  --repeat-last-n N       Window for repeat penalty (default: 64)\n"
                "  --dry-multiplier F      DRY repetition penalty multiplier (default: 0.0 = off)\n"
                "  --dry-base F            DRY exponential base (default: 1.75)\n"
                "  --dry-allowed-length N  DRY allowed match length (default: 2)\n"
                "  --dry-last-n N          DRY lookback window (default: 256)\n"
                "  --thinking VAL          Thinking effort: none|minimal|low|medium|high|xhigh or 0.0..0.99 (default: 0)\n"
                "  --effort VAL            Alias for --thinking\n"
                "  --reasoning-effort VAL  Alias for --thinking\n"
                "  --thinking-budget N     Max thinking tokens (default: auto from effort, 0=unlimited)\n"
                "  --kv-cache MODE         KV cache precision (GPU & CPU): fp16 (default), q8|balanced, q4|n2kv4|compact, or auto\n"
                "  --kv MODE               Alias for --kv-cache\n"
                "  --serve-cache-mb N      Server host-RAM LRU prefix KV cache MiB (default: 512, 0=off)\n"
                "  --prefix-cache-dir PATH Optional directory for disk-spilled prefix KV cache entries\n"
                "  --raw                   Do not wrap prompt in chat template\n"
                "  --tokenize-only         Print prompt token count and exit\n"
                "  --profile               Print stage timings (GPU)\n"
                "  --debug                 Enable verbose HTTP/prompt/generation debug logs (--serve)\n"
                "  --debug-log PATH        Write debug logs to file (implies --debug)\n"
                "  --dry-run               Validate and print resolved config, then exit without loading weights\n",
                argv[0], argv[0], argv[0], argv[0]);
            return 0;
        }
        else if (arg == "--backend" && a + 1 < argc) {
            std::string bk = to_lower_str(argv[++a]);
            if (bk == "cpu") { force_cpu = true; force_gpu = false; }
            else if (bk == "cuda" || bk == "gpu" || bk == "native") { force_cpu = false; force_gpu = true; }
            else if (bk == "auto") { force_cpu = false; force_gpu = false; }
            else {
                std::fprintf(stderr, "Unknown --backend '%s'. Expected: auto, cuda, gpu, native, or cpu.\n", bk.c_str());
                return 1;
            }
        }
        else if (arg == "--cpu") { force_cpu = true; force_gpu = false; }
        else if (arg == "--no-spec") no_spec = true;
        else if (arg == "--cpu-cache-mb" && a + 1 < argc) cpu_cache_mb = std::max(0, std::atoi(argv[++a]));
        else if (arg == "--threads" && a + 1 < argc) num_threads = std::max(1, std::atoi(argv[++a]));
        else if (arg == "--tokenize-only") tokenize_only = true;
        else if (arg == "--cli") cli_mode = true;
        else if (arg == "--serve") serve_mode = true;
        else if (arg == "--raw") raw_mode = true;
        else if (arg == "--profile") profile = true;
        else if (arg == "--model" && a + 1 < argc) wpath = argv[++a];
        else if (arg == "--tokenizer" && a + 1 < argc) tpath = argv[++a];
        else if (arg == "--draft" && a + 1 < argc) dpath = argv[++a];
        else if (arg == "--host" && a + 1 < argc) host = argv[++a];
        else if (arg == "--port" && a + 1 < argc) port = std::atoi(argv[++a]);
        else if (arg == "--serve-cache-mb" && a + 1 < argc) serve_cache_mb = std::max(0, std::atoi(argv[++a]));
        else if (arg == "--prefix-cache-dir" && a + 1 < argc) prefix_cache_dir = argv[++a];
        else if (arg == "--debug") debug_log = true;
        else if (arg == "--debug-log" && a + 1 < argc) { debug_log_path = argv[++a]; debug_log = true; }
        else if (arg == "--dry-run") dry_run = true;
        else if ((arg == "--temp" || arg == "--temperature") && a + 1 < argc) def_sp.temp = std::max(0.0f, static_cast<float>(std::atof(argv[++a])));
        else if (arg == "--top-p" && a + 1 < argc) def_sp.top_p = std::max(0.01f, std::min(1.0f, static_cast<float>(std::atof(argv[++a]))));
        else if (arg == "--min-p" && a + 1 < argc) def_sp.min_p = std::max(0.0f, std::min(1.0f, static_cast<float>(std::atof(argv[++a]))));
        else if (arg == "--repeat-penalty" && a + 1 < argc) def_sp.repeat_penalty = std::max(0.1f, static_cast<float>(std::atof(argv[++a])));
        else if (arg == "--repeat-last-n" && a + 1 < argc) def_sp.repeat_last_n = std::max(0, std::atoi(argv[++a]));
        else if (arg == "--dry-multiplier" && a + 1 < argc) def_sp.dry_multiplier = std::max(0.0f, static_cast<float>(std::atof(argv[++a])));
        else if (arg == "--dry-base" && a + 1 < argc) def_sp.dry_base = std::max(1.0f, static_cast<float>(std::atof(argv[++a])));
        else if (arg == "--dry-allowed-length" && a + 1 < argc) def_sp.dry_allowed_length = std::max(1, std::atoi(argv[++a]));
        else if (arg == "--dry-last-n" && a + 1 < argc) def_sp.dry_penalty_last_n = std::max(0, std::atoi(argv[++a]));
        else if ((arg == "--thinking" || arg == "--effort" || arg == "--reasoning-effort") && a + 1 < argc) thinking_effort = parse_thinking_effort(argv[++a]);
        else if (arg == "--thinking-budget" && a + 1 < argc) thinking_budget_arg = std::max(0, std::atoi(argv[++a]));
        else if ((arg == "--kv-cache" || arg == "--kv") && a + 1 < argc) {
            std::string kv = to_lower_str(argv[++a]);
            if (kv == "auto") { kv_auto = true; }
            else if (kv == "q4" || kv == "n2kv4" || kv == "int4" || kv == "compact") { kv_mode = 1; kv_auto = false; }
            else if (kv == "q8" || kv == "int8" || kv == "balanced") { kv_mode = 2; kv_auto = false; }
            else if (kv == "fp16" || kv == "f16") { kv_mode = 0; kv_auto = false; }
            else {
                std::fprintf(stderr, "Unknown --kv-cache '%s'. Expected: fp16, f16, q8, int8, balanced, q4, n2kv4, int4, compact, or auto.\n", kv.c_str());
                return 1;
            }
        }
        else if (arg == "--prompt" && a + 1 < argc) { prompt = argv[++a]; has_prompt = true; }
        else if (arg == "--max-tokens" && a + 1 < argc) max_tokens = std::atoi(argv[++a]);
        else if (arg == "--draft-k" && a + 1 < argc) draft_k = std::max(1, std::min(DRAFT_MAX_STEPS, std::atoi(argv[++a])));
        else if (arg == "--draft-p-min" && a + 1 < argc) draft_p_min = std::max(0.0f, std::min(1.0f, static_cast<float>(std::atof(argv[++a]))));
        else if (arg == "--prefill-chunk" && a + 1 < argc) { prefill_chunk = std::max(1, std::min(1024, std::atoi(argv[++a]))); prefill_chunk_set = true; }
        else if ((arg == "--max-seq" || arg == "--max-context" || arg == "--ctx") && a + 1 < argc) { max_seq = parse_ctx_len(argv[++a]); max_seq_set = true; }
        else if (arg == "--prompt-file" && a + 1 < argc) { prompt_file = argv[++a]; has_prompt = true; }
        else pos_args.push_back(arg);
    }

    size_t pi = 0;
    if (wpath.empty() && pi < pos_args.size() && file_exists(pos_args[pi])) {
        wpath = pos_args[pi++];
        if (tpath.empty() && pi < pos_args.size() && file_exists(pos_args[pi])) tpath = pos_args[pi++];
    }
    if (!has_prompt && pi < pos_args.size()) { prompt = pos_args[pi++]; has_prompt = true; }
    if (max_tokens < 0 && pi < pos_args.size()) max_tokens = std::atoi(pos_args[pi++].c_str());
    if (dpath.empty() && pi < pos_args.size()) dpath = pos_args[pi++];
    if (no_spec) dpath.clear();

    if (!cli_mode && !serve_mode && !has_prompt) cli_mode = true;
    if (max_tokens < 0) max_tokens = (cli_mode || serve_mode) ? 512 : 128;
    if (!max_seq_set && (cli_mode || serve_mode)) max_seq = 2048;

    if (dry_run) {
        const char* mode_s = serve_mode ? "serve" : (cli_mode ? "cli" : "oneshot");
        const char* bk_s = force_cpu ? "cpu" : (force_gpu ? "cuda" : "auto");
        const char* kv_s = kv_auto ? "auto" : ((kv_mode == 1) ? "q4" : ((kv_mode == 2) ? "q8" : "fp16"));
        std::printf(
            "[Config] mode=%s backend=%s kv=%s max_seq=%d max_tokens=%d prefill_chunk=%d draft=%s draft_k=%d draft_p_min=%.2f no_spec=%d temp=%.2f top_p=%.2f min_p=%.2f repeat_penalty=%.2f repeat_last_n=%d dry_mult=%.2f dry_base=%.2f dry_len=%d dry_last_n=%d think=%.2f think_budget=%d threads=%d cpu_cache_mb=%d host=%s port=%d serve_cache_mb=%d prefix_cache_dir=%s debug=%d debug_log=%s raw=%d profile=%d tokenize_only=%d prompt_file=%s\n",
            mode_s, bk_s, kv_s, max_seq, max_tokens, prefill_chunk,
            dpath.empty() ? "none" : dpath.c_str(), draft_k, draft_p_min, no_spec ? 1 : 0,
            def_sp.temp, def_sp.top_p, def_sp.min_p, def_sp.repeat_penalty, def_sp.repeat_last_n,
            def_sp.dry_multiplier, def_sp.dry_base, def_sp.dry_allowed_length, def_sp.dry_penalty_last_n,
            thinking_effort, thinking_budget_arg, num_threads, cpu_cache_mb,
            host.c_str(), port, serve_cache_mb,
            prefix_cache_dir.empty() ? "none" : prefix_cache_dir.c_str(),
            debug_log ? 1 : 0, debug_log_path.empty() ? "none" : debug_log_path.c_str(),
            raw_mode ? 1 : 0, profile ? 1 : 0, tokenize_only ? 1 : 0,
            prompt_file.empty() ? "none" : prompt_file.c_str());
        return 0;
    }

    if (wpath.empty()) wpath = find_asset(exe_dir, {"neutrino-2-server.weights"});
    if (tpath.empty()) tpath = find_asset(exe_dir, {"tokenizer.json"});
    if (wpath.empty() || tpath.empty()) {
        std::fprintf(stderr, "Could not locate weights or tokenizer.json. Pass --model <weights> --tokenizer <tokenizer.json>.\n");
        return 1;
    }

    if (!prompt_file.empty()) {
        std::FILE* pf = std::fopen(prompt_file.c_str(), "rb");
        if (!pf) { std::fprintf(stderr, "Failed to open prompt file: %s\n", prompt_file.c_str()); return 1; }
        std::fseek(pf, 0, SEEK_END);
        long psz = std::ftell(pf);
        std::fseek(pf, 0, SEEK_SET);
        prompt.resize(static_cast<size_t>(psz));
        if (psz > 0) { size_t nr = std::fread(&prompt[0], 1, static_cast<size_t>(psz), pf); (void)nr; }
        std::fclose(pf);
    }

    auto t0 = std::chrono::steady_clock::now();
    fermion::WeightsFile wf;
    if (!wf.open(wpath)) { std::fprintf(stderr, "Failed to open weights: %s\n", wpath.c_str()); return 1; }
    fermion::BpeTokenizer tok;
    if (!tok.load(tpath)) { std::fprintf(stderr, "Failed to open tokenizer: %s\n", tpath.c_str()); return 1; }

    std::vector<int> oneshot_ids;
    if (!cli_mode && !serve_mode) {
        std::string wrapped = raw_mode ? prompt : format_chat_prompt(prompt, thinking_effort);
        oneshot_ids = tok.encode(wrapped);
        if (tokenize_only) {
            std::printf("[Prompt] tokens=%zu%s\n", oneshot_ids.size(), raw_mode ? " (raw)" : "");
            return 0;
        }
        int min_seq = static_cast<int>(oneshot_ids.size()) + max_tokens + DRAFT_MAX_STEPS + 16;
        if (max_seq < min_seq) max_seq = min_seq;
    }

    cuda_dyn::CudaCtx cu;
    GpuModel gm;
    GpuDraft gd;
    GpuState st;
    fermion::DraftFile df;
    n2_cpu::CpuEngine cpu_eng;

    bool use_gpu = !force_cpu;
    bool use_draft = false;
    int batch_cap = 0;
    cuda_dyn::CUdeviceptr d_taps = 0;
    cuda_dyn::CUdeviceptr d_finals = 0;
    std::pair<size_t, size_t> mi0 = {0, 0}, mi2 = {0, 0};

    if (use_gpu) {
        if (!cu.init(0)) {
            std::fprintf(stderr, "[Backend] CUDA unavailable; falling back to CPU.\n");
            use_gpu = false;
        } else {
            mi0 = cu.mem_info();
            std::printf("[GPU] %s (sm_%d%d) | free=%.1f / %.1f MiB\n",
                cu.dev_name.c_str(), cu.cc_major, cu.cc_minor, mi0.first / 1048576.0, mi0.second / 1048576.0);
            std::fflush(stdout);

            const char* embedded_ptx =
                (cu.cc_major > 8 || (cu.cc_major == 8 && cu.cc_minor >= 6)) ? NEUTRINO2_PTX_SM86 :
                ((cu.cc_major > 7 || (cu.cc_major == 7 && cu.cc_minor >= 5)) ? NEUTRINO2_PTX_SM75 : NEUTRINO2_PTX_SM61);
            if (!cu.load_ptx(embedded_ptx) && !cu.compile_and_load(NEUTRINO2_CUDA_SRC, "neutrino2_kernels.cu")) {
                cu.release();
                std::fprintf(stderr, "[Backend] CUDA kernel load failed; falling back to CPU.\n");
                use_gpu = false;
            }
        }
    }

    if (use_gpu) {
        if (!gm.init(cu, wf)) {
            cu.release();
            std::fprintf(stderr, "[Backend] GPU model allocation failed (insufficient VRAM); falling back to CPU.\n");
            use_gpu = false;
        }
    }

    if (use_gpu) {
        auto mi1 = cu.mem_info();
        if (!prefill_chunk_set && mi1.first > 1800ull * 1048576) prefill_chunk = 1024;
        else if (!prefill_chunk_set && mi1.first > 1500ull * 1048576) prefill_chunk = 512;

        if (kv_auto) {
            auto est_need = [&](int m) -> size_t {
                size_t kv_pair_b = (m == 1) ? static_cast<size_t>(KV_DIM + N_KV_HEADS * 16) :
                                   ((m == 2) ? static_cast<size_t>(2 * KV_DIM + N_KV_HEADS * 16) :
                                               static_cast<size_t>(4 * KV_DIM));
                return (40ull * SLIDING_WINDOW + 8ull * max_seq) * kv_pair_b +
                       256ull * 1048576 + (!dpath.empty() ? 350ull * 1048576 : 0);
            };
            if (mi1.first >= est_need(0) + 128ull * 1048576) kv_mode = 0;
            else if (mi1.first >= est_need(2) + 128ull * 1048576) kv_mode = 2;
            else kv_mode = 1;
            const char* kvs = (kv_mode == 1) ? "q4" : ((kv_mode == 2) ? "q8" : "fp16");
            std::printf("[KV] auto selected %s (free=%.1f MiB, max_seq=%d)\n", kvs, mi1.first / 1048576.0, max_seq);
            std::fflush(stdout);
        }

        if (!dpath.empty()) {
            if (!df.open(dpath)) {
                std::fprintf(stderr, "[Draft] Warning: failed to open %s\n", dpath.c_str());
            } else {
                size_t kv_pair_b = (kv_mode == 1) ? static_cast<size_t>(KV_DIM + N_KV_HEADS * 16) :
                                   ((kv_mode == 2) ? static_cast<size_t>(2 * KV_DIM + N_KV_HEADS * 16) :
                                                     static_cast<size_t>(4 * KV_DIM));
                size_t est_kv_b = (40ull * SLIDING_WINDOW + 8ull * max_seq) * kv_pair_b + 64ull * 1048576;
                size_t est_draft_b = df.mapped_size + 32ull * 1048576;
                if (mi1.first < est_kv_b + est_draft_b) {
                    std::fprintf(stderr, "[Draft] Skipping GPU draft due to tight VRAM (free=%.1f MiB < need=%.1f MiB)\n",
                        mi1.first / 1048576.0, (est_kv_b + est_draft_b) / 1048576.0);
                } else {
                    if (!gd.init(cu, df, prefill_chunk)) {
                        cu.release();
                        std::fprintf(stderr, "[Backend] GPU draft allocation failed (insufficient VRAM); falling back to CPU.\n");
                        use_gpu = false;
                    } else {
                        use_draft = true;
                    }
                }
            }
        }
    }

    if (use_gpu) {
        batch_cap = std::max(prefill_chunk, 9);
        bool ok = st.init(cu, max_seq, batch_cap, use_draft, kv_mode);
        if (ok && use_draft) ok = cu.try_alloc(d_taps, static_cast<size_t>(batch_cap) * 4 * HIDDEN * sizeof(float));
        if (ok) ok = cu.try_alloc(d_finals, static_cast<size_t>(batch_cap) * HIDDEN * sizeof(float));
        if (!ok) {
            cu.release();
            use_draft = false;
            d_taps = 0;
            d_finals = 0;
            std::fprintf(stderr, "[Backend] GPU state allocation failed (insufficient VRAM); falling back to CPU.\n");
            use_gpu = false;
        } else {
            mi2 = cu.mem_info();
        }
    }

    if (force_gpu && !use_gpu) {
        std::fprintf(stderr, "[Backend] Error: --backend cuda/gpu/native requested, but CUDA initialization/allocation failed.\n");
        return 1;
    }

    if (!use_gpu) {
        if (kv_auto) {
            kv_mode = (max_seq >= 8192) ? 1 : 2;
            std::printf("[KV] auto selected %s (backend=cpu, max_seq=%d)\n", kv_mode == 1 ? "q4" : "q8", max_seq);
            std::fflush(stdout);
        }
#ifdef _OPENMP
        if (num_threads > 0) omp_set_num_threads(num_threads);
        int active_threads = omp_get_max_threads();
#else
        int active_threads = 1;
#endif
        if (!prefill_chunk_set) prefill_chunk = 128;
        use_draft = false;
        if (!dpath.empty()) {
            if (!df.mapped && !df.open(dpath)) {
                std::fprintf(stderr, "[Draft] Warning: failed to open %s\n", dpath.c_str());
            } else if (df.mapped) {
                use_draft = true;
                std::printf("[Draft] Loaded FERMSPC1 (%zu tensors, k=%d)\n", df.entries.size(), draft_k);
            }
        }
        cpu_eng.init(wf, use_draft ? &df : nullptr, max_seq, kv_mode, cpu_cache_mb);
        auto t1 = std::chrono::steady_clock::now();
        const char* kv_str = (kv_mode == 1) ? "q4" : ((kv_mode == 2) ? "q8" : "fp16");
        std::printf("[CPU] threads=%d | SIMD=%s | exp_cache=%d MiB (%zu slots)\n",
            active_threads, n2_cpu::cpu_simd_name(), cpu_cache_mb, cpu_eng.exp_cache.max_slots);
        std::printf("[Init] Loaded%s in %.2f s | backend=cpu | max_seq=%d | kv=%s",
            use_draft ? " (+FERMSPC1)" : "", std::chrono::duration<double>(t1 - t0).count(), max_seq, kv_str);
        if (!cli_mode && !serve_mode) std::printf(" | Prompt=%d tokens", static_cast<int>(oneshot_ids.size()));
        std::printf("\n");
        std::fflush(stdout);
    } else {
        auto t1 = std::chrono::steady_clock::now();
        const char* kv_str = (kv_mode == 1) ? "q4" : ((kv_mode == 2) ? "q8" : "fp16");
        std::printf("[Init] Loaded%s in %.2f s | VRAM used=%.1f MiB, free=%.1f MiB | max_seq=%d | kv=%s",
            use_draft ? " (+FERMSPC1)" : "", std::chrono::duration<double>(t1 - t0).count(),
            (mi0.first - mi2.first) / 1048576.0, mi2.first / 1048576.0, max_seq, kv_str);
        if (!cli_mode && !serve_mode) std::printf(" | Prompt=%d tokens", static_cast<int>(oneshot_ids.size()));
        std::printf("\n");
        std::fflush(stdout);
    }

    struct PassSpec { int li; int cache_pass; };
    std::vector<PassSpec> passes;
    for (int i = 0; i < 6; ++i) passes.push_back({i, i});
    for (int i = 6; i < 18; ++i) passes.push_back({i, i});
    for (int i = 6; i < 18; ++i) passes.push_back({i, 24 + (i - 6)});
    for (int i = 6; i < 18; ++i) passes.push_back({i, 36 + (i - 6)});
    for (int i = 18; i < 24; ++i) passes.push_back({i, i});

    const auto* emb_norm = reinterpret_cast<const uint16_t*>(wf.ptr(wf.find("side", "embed_tokens.embed_norm.weight")));
    auto d_final_norm = use_gpu ? gm.get("side", "norm.weight") : 0;
    auto d_final_q = use_gpu ? gm.get("side", "final_input.query") : 0;

    auto prep_embed = [&](const int* tids, int pos0, int B) {
        std::vector<float> h_cpu(static_cast<size_t>(B) * HIDDEN);
        for (int t = 0; t < B; ++t) {
            float* ht = h_cpu.data() + static_cast<size_t>(t) * HIDDEN;
            fermion::vocab_decode_row(wf.embed_idx, tids[t], wf.vocab_cb.data(), ht);
            if (tids[t] < wf.embed_idx.meta.vb_start) fermion::r3_apply_vec(ht, 0, "v51_embed", HIDDEN, true, 256);
            double ss = 0.0;
            for (int c = 0; c < HIDDEN; ++c) ss += static_cast<double>(ht[c]) * ht[c];
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / HIDDEN) + 1e-6f);
            for (int c = 0; c < HIDDEN; ++c) ht[c] *= inv * fermion::bf16_to_fp32(emb_norm[c]);
        }
        cu.h2d_async(st.d_h, h_cpu.data(), static_cast<size_t>(B) * HIDDEN * sizeof(float));
        cu.h2d_async(st.d_pos0, &pos0, sizeof(int));
    };

    auto forward_gpu_device = [&](int pos0, int B, bool need_final, bool need_taps, bool save_snaps, ProfAcc* prof = nullptr) {
        std::vector<cuda_dyn::CUdeviceptr> blocks;
        bool has_prev_loop = false;
        size_t b_bytes = static_cast<size_t>(B) * HIDDEN * sizeof(float);
        for (int p = 0; p < static_cast<int>(passes.size()); ++p) {
            int li = passes[p].li;
            int cache_pass = passes[p].cache_pass;
            if (p == 18 || p == 30) {
                cu.d2d_async(st.d_prev_loop, st.d_h, b_bytes);
                has_prev_loop = true;
                cu.d2d_async(st.d_h, st.d_h05, b_bytes);
            }
            if (p == 42) has_prev_loop = false;
            run_layer_pass_gpu(cu, wf, gm, st, cache_pass, li, pos0, B, blocks, has_prev_loop ? st.d_prev_loop : 0, save_snaps, prof);
            if (li == 5) cu.d2d_async(st.d_h05, st.d_h, b_bytes);
            if (need_taps && (p == 17 || p == 29 || p == 41)) {
                int ti = (p == 17) ? 0 : (p == 29 ? 1 : 2);
                for (int t = 0; t < B; ++t) {
                    cu.d2d_async(d_taps + (static_cast<size_t>(t) * 4 + ti) * HIDDEN * sizeof(float),
                                 st.d_h + static_cast<size_t>(t) * HIDDEN * sizeof(float), HIDDEN * sizeof(float));
                }
            }
        }
        if (!need_final && !need_taps) return;
        launch_block_attn_res(cu, blocks, st.d_h, B, d_final_q, st.d_fin_in);
        int hcols = HIDDEN, ng0 = 0;
        void* afn[] = { &st.d_fin_in, &d_final_norm, &d_finals, &hcols, &ng0 };
        cu.launch("k_rmsnorm_bf16", B, 1, 1, 256, 1, 1, 0, afn);
        if (need_taps) {
            for (int t = 0; t < B; ++t) {
                cu.d2d_async(d_taps + (static_cast<size_t>(t) * 4 + 3) * HIDDEN * sizeof(float),
                             d_finals + static_cast<size_t>(t) * HIDDEN * sizeof(float), HIDDEN * sizeof(float));
            }
        }
    };

    auto forward_gpu = [&](const int* tids, int pos0, int B, bool need_final, bool need_taps, bool save_snaps, ProfAcc* prof = nullptr) {
        prep_embed(tids, pos0, B);
        forward_gpu_device(pos0, B, need_final, need_taps, save_snaps, prof);
    };

    cuda_dyn::CUgraphExec dec_exec = nullptr;
    cuda_dyn::CUgraphExec samp_exec = nullptr;
    cuda_dyn::CUgraphExec logits_exec = nullptr;
    std::unordered_map<int, cuda_dyn::CUgraphExec> spec_execs;
    std::unordered_map<int, cuda_dyn::CUgraphExec> spec_samp_execs;
    std::unordered_map<int, cuda_dyn::CUgraphExec> chat_pf_execs;
    bool can_graph = (use_gpu && !profile && cu.api.cuStreamBeginCapture && cu.api.cuStreamEndCapture &&
                      cu.api.cuGraphInstantiateWithFlags && cu.api.cuGraphLaunch);
    std::mt19937 rng(std::random_device{}());

    auto sample_cpu_vec = [&](const float* h_final_vec, const SampleParams& sp, std::vector<float>& logits_buf,
                              const std::vector<int>* recent_toks = nullptr) -> int {
        if (!sp.needs_sampling()) return cpu_eng.sample_argmax_head(wf, h_final_vec);
        if (logits_buf.size() < static_cast<size_t>(VOCAB_SIZE)) logits_buf.resize(VOCAB_SIZE);
        cpu_eng.compute_logits_batch(wf, h_final_vec, 1, logits_buf.data());
        return sample_logits_cpu(logits_buf.data(), VOCAB_SIZE, sp, rng, recent_toks);
    };

    const std::vector<int> close_think_ids = tok.encode("<|end_message|><|message_model|><|content_text|>");
    const std::vector<int> end_msg_ids = tok.encode("<|end_message|>");
    const std::vector<int> eos_msg_ids = tok.encode("<|content_model_end_sampling|>");

    auto run_chat_turn = [&](int start_pos, const std::vector<int>& in_ids, int limit_toks,
                             const SampleParams& sp, bool allow_thinking, int think_budget,
                             std::vector<int>& recent_toks, int& last_fed_tok,
                             std::vector<int>* fed_toks_out,
                             const std::function<bool(int, const std::string&)>& on_tok,
                             double& pf_s, double& dc_s, int& gen_count, int& end_pos,
                             int* spec_drafted_out = nullptr, int* spec_accepted_out = nullptr,
                             const std::function<void()>& after_prefill_cb = nullptr,
                             bool allow_multi_msg = false) {
        int n_in = static_cast<int>(in_ids.size());
        auto pf0 = std::chrono::steady_clock::now();
        int next_tok = -1;
        last_fed_tok = in_ids.empty() ? -1 : in_ids.back();
        if (fed_toks_out) {
            for (int tid : in_ids) fed_toks_out->push_back(tid);
        }
        const bool need_cpu_sample = sp.needs_sampling();
        const size_t recent_cap = static_cast<size_t>(std::max({256, sp.repeat_last_n, sp.dry_penalty_last_n}));
        std::vector<float> h_logits;
        if (need_cpu_sample) h_logits.resize(VOCAB_SIZE);

        auto push_recent = [&](int tid) {
            if (tid >= 0 && tid < 199998) {
                recent_toks.push_back(tid);
                if (recent_toks.size() > recent_cap) {
                    recent_toks.erase(recent_toks.begin(), recent_toks.begin() + static_cast<std::ptrdiff_t>(recent_toks.size() - recent_cap));
                }
            }
        };

        if (use_gpu) {
            for (int off = 0; off < n_in; off += prefill_chunk) {
                int chunk = std::min(prefill_chunk, n_in - off);
                bool is_last = (off + chunk == n_in);
                if (can_graph && !use_draft && chunk == prefill_chunk && !is_last) {
                    int pf_key = (st.use_mma && chunk >= 16) ? choose_prefill_splits(start_pos + off + chunk - 1, chunk, st.max_prefill_split) : 1;
                    auto& chat_pf_exec = chat_pf_execs[pf_key];
                    prep_embed(in_ids.data() + off, start_pos + off, chunk);
                    if (!chat_pf_exec) {
                        cuda_dyn::CUgraph g_cap = nullptr;
                        cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                        forward_gpu_device(start_pos + off, chunk, false, false, false, nullptr);
                        cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                        cu.check(cu.api.cuGraphInstantiateWithFlags(&chat_pf_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                        if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                    }
                    cu.check(cu.api.cuGraphLaunch(chat_pf_exec, cu.stream), "cuGraphLaunch");
                } else {
                    forward_gpu(in_ids.data() + off, start_pos + off, chunk, is_last || use_draft, use_draft, false, nullptr);
                }
                if (use_draft) gd.append_ctx_batch(cu, d_taps, start_pos + off, chunk);
                if (is_last) {
                    sample_head_gpu(cu, wf, gm, st, d_finals + static_cast<size_t>(chunk - 1) * HIDDEN * sizeof(float), 1, &next_tok, true, &sp, &rng, &recent_toks);
                }
            }
            cu.sync();
        } else {
            for (int off = 0; off < n_in; off += prefill_chunk) {
                int chunk = std::min(prefill_chunk, n_in - off);
                bool is_last = (off + chunk == n_in);
                std::vector<float> h_chunk(static_cast<size_t>(chunk) * HIDDEN);
                std::vector<float> taps_chunk(use_draft ? static_cast<size_t>(chunk) * 4 * HIDDEN : 0);
                cpu_eng.forward_batch(wf, in_ids.data() + off, start_pos + off, chunk, is_last || use_draft, h_chunk.data(), use_draft ? taps_chunk.data() : nullptr, nullptr);
                if (use_draft) cpu_eng.draft.append_ctx_batch(df, taps_chunk.data(), start_pos + off, chunk);
                if (is_last) {
                    next_tok = sample_cpu_vec(h_chunk.data() + static_cast<size_t>(chunk - 1) * HIDDEN, sp, h_logits, &recent_toks);
                }
            }
        }
        pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pf0).count();
        if (after_prefill_cb) after_prefill_cb();

        auto dc0 = std::chrono::steady_clock::now();
        gen_count = 0;
        int cur_pos = start_pos + n_in;
        std::vector<float> h_final_cpu(HIDDEN);
        bool in_thinking = false;
        bool thinking_forced_closed = false;
        int think_toks = 0;
        std::vector<int> think_hist;
        int total_drafted = 0, total_accepted = 0;

        auto force_close_thinking = [&](int& pos_io, int& next_tok_out) -> bool {
            thinking_forced_closed = true;
            in_thinking = false;
            on_tok(200010, "");
            on_tok(200004, "");
            int n_close = static_cast<int>(close_think_ids.size());
            if (n_close <= 0 || pos_io + n_close + 1 >= max_seq) return false;
            if (use_gpu) {
                forward_gpu(close_think_ids.data(), pos_io, n_close, true, use_draft, false, nullptr);
                if (use_draft) gd.append_ctx_batch(cu, d_taps, pos_io, n_close);
                sample_head_gpu(cu, wf, gm, st, d_finals + static_cast<size_t>(n_close - 1) * HIDDEN * sizeof(float), 1, &next_tok_out, true, &sp, &rng, &recent_toks);
            } else {
                std::vector<float> h_cl(static_cast<size_t>(n_close) * HIDDEN);
                std::vector<float> t_cl(use_draft ? static_cast<size_t>(n_close) * 4 * HIDDEN : 0);
                cpu_eng.forward_batch(wf, close_think_ids.data(), pos_io, n_close, true, h_cl.data(), use_draft ? t_cl.data() : nullptr, nullptr);
                if (use_draft) cpu_eng.draft.append_ctx_batch(df, t_cl.data(), pos_io, n_close);
                next_tok_out = sample_cpu_vec(h_cl.data() + static_cast<size_t>(n_close - 1) * HIDDEN, sp, h_logits, &recent_toks);
            }
            for (int tid : close_think_ids) {
                if (fed_toks_out) fed_toks_out->push_back(tid);
                last_fed_tok = tid;
            }
            pos_io += n_close;
            return true;
        };

        auto track_and_emit = [&](int tid, bool& need_force_close, bool& should_stop) -> bool {
            need_force_close = false;
            should_stop = false;
            if (tid == tok.eos_id) { should_stop = true; return false; }
            if (!allow_thinking && !allow_multi_msg && tid == 200010) { should_stop = true; return false; }
            if (thinking_forced_closed && tid == 200008) { should_stop = true; return false; }
            ++gen_count;
            push_recent(tid);
            if (tid == 200008) {
                in_thinking = true;
                think_toks = 0;
                think_hist.clear();
            } else if (tid == 200010 || tid == 200004) {
                in_thinking = false;
            } else if (in_thinking && tid != 200001) {
                ++think_toks;
                think_hist.push_back(tid);
                if (think_hist.size() > 256) {
                    think_hist.erase(think_hist.begin(), think_hist.begin() + static_cast<std::ptrdiff_t>(think_hist.size() - 256));
                }
            }
            std::string piece = tok.decode({tid});
            if (!on_tok(tid, piece)) { should_stop = true; return false; }
            if (in_thinking && !thinking_forced_closed) {
                if ((think_budget > 0 && think_toks >= think_budget) || detect_thinking_loop(think_hist)) {
                    need_force_close = true;
                }
            }
            return true;
        };

        const bool use_spec_turn = use_draft;
        if (!use_spec_turn) {
            for (int g = 0; g < limit_toks; ++g) {
                bool need_close = false, should_stop = false;
                if (!track_and_emit(next_tok, need_close, should_stop) || should_stop) break;
                if (cur_pos + 1 >= max_seq) break;
                if (need_close) {
                    if (g + 1 >= limit_toks) break;
                    if (!force_close_thinking(cur_pos, next_tok)) break;
                    continue;
                }
                if (g + 1 < limit_toks) {
                    int cur_tok = next_tok;
                    if (use_gpu) {
                        if (can_graph && !need_cpu_sample) {
                            prep_embed(&cur_tok, cur_pos, 1);
                            if (!dec_exec) {
                                cuda_dyn::CUgraph g_cap = nullptr;
                                cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                                forward_gpu_device(cur_pos, 1, true, false, false, nullptr);
                                sample_head_gpu(cu, wf, gm, st, d_finals, 1, &next_tok, false);
                                cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                                cu.check(cu.api.cuGraphInstantiateWithFlags(&dec_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                                if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                            }
                            cu.check(cu.api.cuGraphLaunch(dec_exec, cu.stream), "cuGraphLaunch");
                            cu.d2h_async(&next_tok, st.d_best, sizeof(int));
                            cu.sync();
                        } else if (can_graph && need_cpu_sample) {
                            prep_embed(&cur_tok, cur_pos, 1);
                            if (prep_gpu_sample(cu, st, sp, rng, &recent_toks, false)) {
                                if (!samp_exec) {
                                    cuda_dyn::CUgraph g_cap = nullptr;
                                    cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                                    forward_gpu_device(cur_pos, 1, true, false, false, nullptr);
                                    launch_gpu_sample(cu, wf, gm, st, d_finals);
                                    cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                                    cu.check(cu.api.cuGraphInstantiateWithFlags(&samp_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                                    if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                                }
                                cu.check(cu.api.cuGraphLaunch(samp_exec, cu.stream), "cuGraphLaunch");
                                cu.d2h_async(&next_tok, st.d_best, sizeof(int));
                                cu.sync();
                                if (next_tok < 0) {
                                    compute_logits_gpu(cu, wf, gm, st, d_finals, 1);
                                    cu.d2h_async(h_logits.data(), st.d_logits, static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
                                    cu.sync();
                                    next_tok = sample_logits_cpu(h_logits.data(), VOCAB_SIZE, sp, rng, &recent_toks);
                                }
                            } else {
                                if (!logits_exec) {
                                    cuda_dyn::CUgraph g_cap = nullptr;
                                    cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                                    forward_gpu_device(cur_pos, 1, true, false, false, nullptr);
                                    compute_logits_gpu(cu, wf, gm, st, d_finals, 1);
                                    cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                                    cu.check(cu.api.cuGraphInstantiateWithFlags(&logits_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                                    if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                                }
                                cu.check(cu.api.cuGraphLaunch(logits_exec, cu.stream), "cuGraphLaunch");
                                cu.d2h_async(h_logits.data(), st.d_logits, static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
                                cu.sync();
                                next_tok = sample_logits_cpu(h_logits.data(), VOCAB_SIZE, sp, rng, &recent_toks);
                            }
                        } else {
                            forward_gpu(&cur_tok, cur_pos, 1, true, false, false, nullptr);
                            sample_head_gpu(cu, wf, gm, st, d_finals, 1, &next_tok, true, &sp, &rng, &recent_toks);
                        }
                    } else {
                        cpu_eng.forward_batch(wf, &cur_tok, cur_pos, 1, true, h_final_cpu.data(), nullptr, nullptr);
                        next_tok = sample_cpu_vec(h_final_cpu.data(), sp, h_logits, &recent_toks);
                    }
                    if (fed_toks_out) fed_toks_out->push_back(cur_tok);
                    last_fed_tok = cur_tok;
                    ++cur_pos;
                } else if (cur_pos + 1 < max_seq) {
                    if (use_gpu) {
                        forward_gpu(&next_tok, cur_pos, 1, false, use_draft, false, nullptr);
                        if (use_draft) gd.append_ctx_batch(cu, d_taps, cur_pos, 1);
                        cu.sync();
                    } else {
                        std::vector<float> dummy(HIDDEN);
                        std::vector<float> dtap(use_draft ? 4 * HIDDEN : 0);
                        cpu_eng.forward_batch(wf, &next_tok, cur_pos, 1, false, dummy.data(), use_draft ? dtap.data() : nullptr, nullptr);
                        if (use_draft) cpu_eng.draft.append_ctx_batch(df, dtap.data(), cur_pos, 1);
                    }
                    if (fed_toks_out) fed_toks_out->push_back(next_tok);
                    last_fed_tok = next_tok;
                    ++cur_pos;
                }
            }
        } else {
            // Speculative decoding loop (GPU & CPU, greedy+sampled with adaptive P_MIN, per-M graphs)
            int cur_tok = next_tok;
            const int spec_M_max = draft_k + 1;
            if (use_gpu && can_graph && spec_execs.empty() && spec_samp_execs.empty()) {
                st.init_snaps(cu, spec_M_max);
            }
            std::vector<int> drafted;
            std::vector<float> draft_probs;
            std::vector<std::vector<std::pair<int, float>>> draft_dists;
            std::vector<int> rec_tmp;
            while (gen_count < limit_toks) {
                bool need_close = false, should_stop = false;
                if (!track_and_emit(cur_tok, need_close, should_stop) || should_stop) break;
                if (cur_pos + 1 >= max_seq) break;
                if (gen_count >= limit_toks) {
                    if (use_gpu) {
                        forward_gpu(&cur_tok, cur_pos, 1, false, use_draft, false, nullptr);
                        if (use_draft) gd.append_ctx_batch(cu, d_taps, cur_pos, 1);
                        cu.sync();
                    } else {
                        std::vector<float> dummy(HIDDEN);
                        std::vector<float> dtap(use_draft ? 4 * HIDDEN : 0);
                        cpu_eng.forward_batch(wf, &cur_tok, cur_pos, 1, false, dummy.data(), use_draft ? dtap.data() : nullptr, nullptr);
                        if (use_draft) cpu_eng.draft.append_ctx_batch(df, dtap.data(), cur_pos, 1);
                    }
                    if (fed_toks_out) fed_toks_out->push_back(cur_tok);
                    last_fed_tok = cur_tok;
                    ++cur_pos;
                    break;
                }
                if (need_close) {
                    if (!force_close_thinking(cur_pos, cur_tok)) break;
                    continue;
                }

                int rem = std::min(limit_toks - gen_count, max_seq - cur_pos - 2);
                if (rem < 0) rem = 0;
                int cur_k = std::min(draft_k, rem);
                drafted.clear();
                draft_probs.clear();
                draft_dists.clear();

                int dtok = cur_tok;
                rec_tmp = recent_toks;
                for (int s = 0; s < cur_k; ++s) {
                    float dprob = 1.0f;
                    std::vector<std::pair<int, float>> ddist;
                    int nxt = use_gpu
                        ? draft_step_gpu(cu, wf, gm, st, gd, emb_norm, 0, dtok, cur_pos + s, s,
                            (draft_p_min > 0.0f || need_cpu_sample) ? &dprob : nullptr,
                            need_cpu_sample ? &ddist : nullptr,
                            need_cpu_sample ? &sp : nullptr,
                            need_cpu_sample ? &rng : nullptr,
                            need_cpu_sample ? &rec_tmp : nullptr,
                            draft_p_min > 0.0f, can_graph)
                        : draft_step_cpu(wf, df, cpu_eng, emb_norm, dtok, cur_pos + s, s,
                            (draft_p_min > 0.0f || need_cpu_sample) ? &dprob : nullptr,
                            need_cpu_sample ? &ddist : nullptr,
                            need_cpu_sample ? &sp : nullptr,
                            need_cpu_sample ? &rng : nullptr,
                            need_cpu_sample ? &rec_tmp : nullptr,
                            draft_p_min > 0.0f);
                    if (draft_p_min > 0.0f && dprob < draft_p_min) break;
                    drafted.push_back(nxt);
                    if (need_cpu_sample) {
                        draft_probs.push_back(std::max(1e-8f, dprob));
                        draft_dists.push_back(std::move(ddist));
                        if (nxt >= 0 && nxt < 199998) rec_tmp.push_back(nxt);
                    }
                    dtok = nxt;
                    if (nxt == tok.eos_id || (!allow_thinking && nxt == 200010)) break;
                }

                int actual_k = static_cast<int>(drafted.size());
                total_drafted += actual_k;
                int M = actual_k + 1;
                std::vector<int> verify_toks(M);
                verify_toks[0] = cur_tok;
                for (int i = 0; i < actual_k; ++i) verify_toks[i + 1] = drafted[i];

                int matched = 0;
                bool stopped = false;
                bool accepted_need_close = false;
                int next_after = 0;

                if (use_gpu && !need_cpu_sample) {
                    std::vector<int> preds(M);
                    if (can_graph) {
                        auto& g_exec = spec_execs[M];
                        prep_embed(verify_toks.data(), cur_pos, M);
                        if (!g_exec) {
                            cuda_dyn::CUgraph g_cap = nullptr;
                            cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                            forward_gpu_device(cur_pos, M, true, true, true, nullptr);
                            sample_head_gpu(cu, wf, gm, st, d_finals, M, preds.data(), false);
                            cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                            cu.check(cu.api.cuGraphInstantiateWithFlags(&g_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                            if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                        }
                        cu.check(cu.api.cuGraphLaunch(g_exec, cu.stream), "cuGraphLaunch");
                        cu.d2h_async(preds.data(), st.d_best, static_cast<size_t>(M) * sizeof(int));
                        cu.sync();
                    } else {
                        st.init_snaps(cu, M);
                        forward_gpu(verify_toks.data(), cur_pos, M, true, true, true);
                        sample_head_gpu(cu, wf, gm, st, d_finals, M, preds.data());
                    }
                    for (int i = 0; i < actual_k; ++i) {
                        if (preds[i] == drafted[i]) {
                            ++matched;
                            ++total_accepted;
                            bool nc = false, ss = false;
                            if (!track_and_emit(drafted[i], nc, ss) || ss || gen_count >= limit_toks) { stopped = true; break; }
                            if (nc) { accepted_need_close = true; break; }
                        } else {
                            break;
                        }
                    }
                    next_after = preds[matched];
                    if (matched < actual_k) st.restore_snap(cu, matched);
                    gd.append_ctx_batch(cu, d_taps, cur_pos, matched + 1);
                } else if (use_gpu && need_cpu_sample) {
                    std::vector<std::vector<int>> rec_vecs(M);
                    std::vector<const std::vector<int>*> rec_ptrs(M);
                    rec_vecs[0] = recent_toks;
                    rec_ptrs[0] = &rec_vecs[0];
                    for (int i = 0; i < actual_k; ++i) {
                        rec_vecs[i + 1] = rec_vecs[i];
                        if (drafted[i] >= 0 && drafted[i] < 199998) rec_vecs[i + 1].push_back(drafted[i]);
                        rec_ptrs[i + 1] = &rec_vecs[i + 1];
                    }
                    bool prep_ok = prep_gpu_sample_batch(cu, st, sp, rec_ptrs, M, false);
                    std::vector<std::vector<std::pair<int, float>>> p_dists;
                    if (prep_ok && can_graph) {
                        auto& gs_exec = spec_samp_execs[M];
                        prep_embed(verify_toks.data(), cur_pos, M);
                        if (!gs_exec) {
                            cuda_dyn::CUgraph g_cap = nullptr;
                            cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                            forward_gpu_device(cur_pos, M, true, true, true, nullptr);
                            launch_gpu_sample_dist_batch(cu, wf, gm, st, d_finals, M);
                            cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                            cu.check(cu.api.cuGraphInstantiateWithFlags(&gs_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                            if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                        }
                        cu.check(cu.api.cuGraphLaunch(gs_exec, cu.stream), "cuGraphLaunch");
                        read_gpu_sparse_dists(cu, st, M, sp, rng, rec_ptrs, p_dists, nullptr);
                    } else if (prep_ok) {
                        st.init_snaps(cu, M);
                        forward_gpu(verify_toks.data(), cur_pos, M, true, true, true);
                        launch_gpu_sample_dist_batch(cu, wf, gm, st, d_finals, M);
                        read_gpu_sparse_dists(cu, st, M, sp, rng, rec_ptrs, p_dists, nullptr);
                    } else {
                        st.init_snaps(cu, M);
                        forward_gpu(verify_toks.data(), cur_pos, M, true, true, true);
                        compute_logits_gpu(cu, wf, gm, st, d_finals, M);
                        std::vector<float> v_logits(static_cast<size_t>(M) * VOCAB_SIZE);
                        cu.d2h_async(v_logits.data(), st.d_logits, v_logits.size() * sizeof(float));
                        cu.sync();
                        p_dists.resize(M);
                        for (int i = 0; i < M; ++i) {
                            sample_probs_cpu(v_logits.data() + static_cast<size_t>(i) * VOCAB_SIZE, VOCAB_SIZE, sp, rng, rec_ptrs[i], &p_dists[i], nullptr, false);
                        }
                    }
                    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                    bool rejected = false;
                    for (int i = 0; i < actual_k; ++i) {
                        float p_val = prob_lookup(p_dists[i], drafted[i]);
                        float q_val = draft_probs[i];
                        if (u01(rng) <= std::min(1.0f, p_val / q_val)) {
                            ++matched;
                            ++total_accepted;
                            bool nc = false, ss = false;
                            if (!track_and_emit(drafted[i], nc, ss) || ss || gen_count >= limit_toks) { stopped = true; break; }
                            if (nc) { accepted_need_close = true; break; }
                        } else {
                            next_after = sample_residual_cpu(p_dists[i], draft_dists[i], rng);
                            rejected = true;
                            break;
                        }
                    }
                    if (!stopped && !accepted_need_close && !rejected) {
                        next_after = draw_from_sparse_dist(p_dists[matched], rng, nullptr);
                    }
                    if (matched < actual_k) st.restore_snap(cu, matched);
                    gd.append_ctx_batch(cu, d_taps, cur_pos, matched + 1);
                } else {
                    std::vector<float> v_finals(static_cast<size_t>(M) * HIDDEN);
                    std::vector<float> v_taps(static_cast<size_t>(M) * 4 * HIDDEN);
                    std::vector<n2_cpu::ConvSnapshot> snaps(M);
                    for (int i = 0; i < M; ++i) snaps[i].save(cpu_eng.st);
                    cpu_eng.forward_batch(wf, verify_toks.data(), cur_pos, M, true, v_finals.data(), v_taps.data(), &snaps);
                    if (!need_cpu_sample) {
                        std::vector<int> preds(M);
                        cpu_eng.sample_argmax_head_batch(wf, v_finals.data(), M, preds.data());
                        for (int i = 0; i < actual_k; ++i) {
                            if (preds[i] == drafted[i]) {
                                ++matched;
                                ++total_accepted;
                                bool nc = false, ss = false;
                                if (!track_and_emit(drafted[i], nc, ss) || ss || gen_count >= limit_toks) { stopped = true; break; }
                                if (nc) { accepted_need_close = true; break; }
                            } else {
                                break;
                            }
                        }
                        next_after = preds[matched];
                    } else {
                        std::vector<float> v_logits(static_cast<size_t>(M) * VOCAB_SIZE);
                        cpu_eng.compute_logits_batch(wf, v_finals.data(), M, v_logits.data());
                        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                        std::vector<int> rec_ver = recent_toks;
                        bool rejected = false;
                        for (int i = 0; i < actual_k; ++i) {
                            std::vector<std::pair<int, float>> p_dist;
                            int p_tok = sample_probs_cpu(v_logits.data() + static_cast<size_t>(i) * VOCAB_SIZE, VOCAB_SIZE, sp, rng, &rec_ver, &p_dist, nullptr, false);
                            (void)p_tok;
                            float p_val = prob_lookup(p_dist, drafted[i]);
                            float q_val = draft_probs[i];
                            if (u01(rng) <= std::min(1.0f, p_val / q_val)) {
                                ++matched;
                                ++total_accepted;
                                if (drafted[i] >= 0 && drafted[i] < 199998) rec_ver.push_back(drafted[i]);
                                bool nc = false, ss = false;
                                if (!track_and_emit(drafted[i], nc, ss) || ss || gen_count >= limit_toks) { stopped = true; break; }
                                if (nc) { accepted_need_close = true; break; }
                            } else {
                                next_after = sample_residual_cpu(p_dist, draft_dists[i], rng);
                                rejected = true;
                                break;
                            }
                        }
                        if (!stopped && !accepted_need_close && !rejected) {
                            next_after = sample_logits_cpu(v_logits.data() + static_cast<size_t>(matched) * VOCAB_SIZE, VOCAB_SIZE, sp, rng, &rec_ver);
                        }
                    }
                    if (matched < actual_k) snaps[matched].restore(cpu_eng.st);
                    cpu_eng.draft.append_ctx_batch(df, v_taps.data(), cur_pos, matched + 1);
                }

                for (int i = 0; i <= matched; ++i) {
                    if (fed_toks_out) fed_toks_out->push_back(verify_toks[i]);
                    last_fed_tok = verify_toks[i];
                }
                cur_pos += matched + 1;
                if (stopped) break;
                if (accepted_need_close) {
                    if (!force_close_thinking(cur_pos, cur_tok)) break;
                    continue;
                }
                cur_tok = next_after;
            }
        }
        if (spec_drafted_out) *spec_drafted_out = total_drafted;
        if (spec_accepted_out) *spec_accepted_out = total_accepted;
        dc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - dc0).count();
        end_pos = cur_pos;
    };

    auto reset_state = [&]() {
        if (use_gpu) {
            st.reset(cu);
            if (use_draft) gd.reset(cu);
        } else {
            cpu_eng.reset();
        }
    };

    auto destroy_graphs = [&]() {
        if (!use_gpu) return;
        if (dec_exec && cu.api.cuGraphExecDestroy) cu.api.cuGraphExecDestroy(dec_exec);
        if (samp_exec && cu.api.cuGraphExecDestroy) cu.api.cuGraphExecDestroy(samp_exec);
        if (logits_exec && cu.api.cuGraphExecDestroy) cu.api.cuGraphExecDestroy(logits_exec);
        for (auto& kv : spec_execs) if (kv.second && cu.api.cuGraphExecDestroy) cu.api.cuGraphExecDestroy(kv.second);
        for (auto& kv : spec_samp_execs) if (kv.second && cu.api.cuGraphExecDestroy) cu.api.cuGraphExecDestroy(kv.second);
        for (auto& kv : chat_pf_execs) if (kv.second && cu.api.cuGraphExecDestroy) cu.api.cuGraphExecDestroy(kv.second);
        gd.destroy_graphs(cu);
    };

    auto feed_closing_end_msg = [&](int& end_pos, int& last_fed_tok, std::vector<int>* fed_toks_out, bool with_eos_tok = false) {
        std::vector<int> close_seq;
        if (last_fed_tok != 200010 && last_fed_tok != tok.eos_id) {
            close_seq.insert(close_seq.end(), end_msg_ids.begin(), end_msg_ids.end());
        }
        if (with_eos_tok && last_fed_tok != tok.eos_id) {
            close_seq.insert(close_seq.end(), eos_msg_ids.begin(), eos_msg_ids.end());
        }
        if (close_seq.empty() || end_pos + static_cast<int>(close_seq.size()) >= max_seq) return;
        int n_em = static_cast<int>(close_seq.size());
        if (use_gpu) {
            forward_gpu(close_seq.data(), end_pos, n_em, false, use_draft, false, nullptr);
            if (use_draft) gd.append_ctx_batch(cu, d_taps, end_pos, n_em);
            cu.sync();
        } else {
            std::vector<float> dummy(static_cast<size_t>(n_em) * HIDDEN);
            std::vector<float> dtap(use_draft ? static_cast<size_t>(n_em) * 4 * HIDDEN : 0);
            cpu_eng.forward_batch(wf, close_seq.data(), end_pos, n_em, false, dummy.data(), use_draft ? dtap.data() : nullptr, nullptr);
            if (use_draft) cpu_eng.draft.append_ctx_batch(df, dtap.data(), end_pos, n_em);
        }
        for (int tid : close_seq) {
            if (fed_toks_out) fed_toks_out->push_back(tid);
            last_fed_tok = tid;
        }
        end_pos += n_em;
    };

    if (cli_mode) {
        const int eff_think_budget = (thinking_budget_arg >= 0) ? thinking_budget_arg : default_thinking_budget(thinking_effort);
        std::printf("[CLI] Ready. Effort=%s | Commands: /clear (reset context), /exit or /quit\n\n", format_effort_str(thinking_effort).c_str());
        std::fflush(stdout);
        int cur_pos = 0;
        bool has_sys = false;
        std::vector<int> recent_toks;
        std::string line;
        while (true) {
            std::printf("You> ");
            std::fflush(stdout);
            if (!read_cli_line(line)) break;
            if (line == "/exit" || line == "/quit") break;
            if (line == "/clear") {
                reset_state();
                recent_toks.clear();
                cur_pos = 0;
                has_sys = false;
                std::printf("[CLI] Context cleared.\n\n");
                continue;
            }
            if (line.empty()) continue;

            std::string seg;
            if (!has_sys) {
                seg = "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>"
                      "<|message_system|><|content_text|>Thinking effort level: " + format_effort_str(thinking_effort) + "<|end_message|>";
            }
            seg += "<|message_user|><|content_text|>" + line + "<|end_message|>" +
                   ((thinking_effort > 0.0f) ? "" : "<|message_model|><|content_text|>");
            auto turn_ids = tok.encode(seg);
            if (cur_pos + static_cast<int>(turn_ids.size()) + 32 >= max_seq) {
                reset_state();
                recent_toks.clear();
                cur_pos = 0;
                has_sys = false;
                turn_ids = tok.encode(format_chat_prompt(line, thinking_effort));
                std::printf("[CLI] Context limit reached; reset.\n");
            }
            has_sys = true;

            double pf_s = 0.0, dc_s = 0.0;
            int gen_count = 0, end_pos = 0, last_fed_tok = -1, sp_dr = 0, sp_ac = 0;
            int avail = std::min(max_tokens, max_seq - cur_pos - static_cast<int>(turn_ids.size()) - 2);
            bool in_thinking = false;
            std::printf("Neutrino> ");
            std::fflush(stdout);
            run_chat_turn(cur_pos, turn_ids, std::max(1, avail), def_sp, thinking_effort > 0.0f, eff_think_budget,
                recent_toks, last_fed_tok, nullptr,
                [&](int tid, const std::string& piece) {
                    if (tid == 200008) { in_thinking = true; std::printf("\n[Thinking]\n"); std::fflush(stdout); return true; }
                    if (tid == 200010) {
                        if (in_thinking) { std::printf("\n[/Thinking]\n"); std::fflush(stdout); in_thinking = false; }
                        return true;
                    }
                    if (tid == 200001) return true;
                    if (tid == 200004) {
                        if (in_thinking) { std::printf("\n[/Thinking]\n"); std::fflush(stdout); in_thinking = false; }
                        return true;
                    }
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                    return true;
                }, pf_s, dc_s, gen_count, end_pos, &sp_dr, &sp_ac);

            feed_closing_end_msg(end_pos, last_fed_tok, nullptr);
            cur_pos = end_pos;
            if (use_draft && sp_dr > 0) {
                std::printf("\n[prefill %d tok @ %.2f tok/s | decode %d tok @ %.2f tok/s | spec %.0f%% (%d/%d) | ctx %d/%d]\n\n",
                    static_cast<int>(turn_ids.size()), turn_ids.size() / std::max(1e-6, pf_s),
                    gen_count, gen_count / std::max(1e-6, dc_s),
                    100.0 * sp_ac / sp_dr, sp_ac, sp_dr, cur_pos, max_seq);
            } else {
                std::printf("\n[prefill %d tok @ %.2f tok/s | decode %d tok @ %.2f tok/s | ctx %d/%d]\n\n",
                    static_cast<int>(turn_ids.size()), turn_ids.size() / std::max(1e-6, pf_s),
                    gen_count, gen_count / std::max(1e-6, dc_s), cur_pos, max_seq);
            }
            std::fflush(stdout);
        }
        destroy_graphs();
        return 0;
    }

    if (serve_mode) {
#ifdef _WIN32
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            std::fprintf(stderr, "WSAStartup failed\n");
            return 1;
        }
#endif
        sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv == BAD_SOCK) { std::fprintf(stderr, "socket() failed\n"); return 1; }
        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) addr.sin_addr.s_addr = htonl(INADDR_ANY);
        if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(srv, 8) != 0) {
            std::fprintf(stderr, "Failed to bind/listen on %s:%d\n", host.c_str(), port);
            sock_close(srv);
            return 1;
        }
        FILE* dbg_fp = nullptr;
        if (!debug_log_path.empty()) {
            size_t slash = debug_log_path.find_last_of("/\\");
            if (slash != std::string::npos && slash > 0) {
                std::string pdir = debug_log_path.substr(0, slash);
#ifdef _WIN32
                _mkdir(pdir.c_str());
#else
                mkdir(pdir.c_str(), 0755);
#endif
            }
            dbg_fp = std::fopen(debug_log_path.c_str(), "ab");
            if (!dbg_fp) {
                std::fprintf(stderr, "[Server] WARNING: failed to open --debug-log '%s'\n", debug_log_path.c_str());
            }
        }
        auto dbg_log = [&](const char* tag, const std::string& msg) {
            if (!debug_log) return;
            std::time_t now = std::time(nullptr);
            std::tm tmv{};
#ifdef _WIN32
            localtime_s(&tmv, &now);
#else
            localtime_r(&now, &tmv);
#endif
            char ts[32];
            std::strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tmv);
            std::fprintf(stdout, "[DEBUG %s %s] %s\n", ts, tag, msg.c_str());
            std::fflush(stdout);
            if (dbg_fp) {
                std::fprintf(dbg_fp, "[DEBUG %s %s] %s\n", ts, tag, msg.c_str());
                std::fflush(dbg_fp);
            }
        };

        ServePrefixCache pcache;
        pcache.init(serve_cache_mb, prefix_cache_dir, kv_mode, use_draft);
        char srv_banner[512];
        std::snprintf(srv_banner, sizeof(srv_banner),
            "[Server] OpenAI-compatible API listening on http://%s:%d/v1 (prefix_cache=%d MiB%s%s%s%s)\n",
            host.c_str(), port, serve_cache_mb,
            prefix_cache_dir.empty() ? "" : ", disk=",
            prefix_cache_dir.empty() ? "" : prefix_cache_dir.c_str(),
            debug_log ? ", debug=on" : "",
            debug_log_path.empty() ? "" : (", debug_log=" + debug_log_path).c_str());
        std::fputs(srv_banner, stdout);
        std::fflush(stdout);
        if (dbg_fp) {
            std::fputs(srv_banner, dbg_fp);
            std::fflush(dbg_fp);
        }

        std::vector<int> srv_cached_toks;
        uint64_t req_seq = 0;

        auto make_timings = [](int new_prompt_n, int cached_prefix, double pf_s, int gen_count, double dc_s, bool draft_on, int sp_dr, int sp_ac, bool from_disk, bool from_rollback = false) {
            double pf_ms = pf_s * 1000.0, dc_ms = dc_s * 1000.0;
            nlohmann::json tj = {
                {"prompt_n", new_prompt_n}, {"prompt_cached_n", cached_prefix}, {"prompt_ms", pf_ms},
                {"prompt_per_second", new_prompt_n / std::max(1e-6, pf_s)},
                {"predicted_n", gen_count}, {"predicted_ms", dc_ms},
                {"predicted_per_second", gen_count / std::max(1e-6, dc_s)},
                {"total_ms", pf_ms + dc_ms}
            };
            if (from_disk) tj["cache_from_disk"] = true;
            if (from_rollback) tj["cache_from_rollback"] = true;
            if (draft_on) { tj["spec_drafted"] = sp_dr; tj["spec_accepted"] = sp_ac; }
            return tj;
        };

        auto restore_prefix_for_req = [&](const std::vector<int>& p_ids, bool& from_disk_out, bool& from_rollback_out, bool keep_rollback = false) -> int {
            int hit = pcache.find_and_restore(p_ids, use_gpu, cu, st, gd, cpu_eng, srv_cached_toks, from_disk_out, from_rollback_out, keep_rollback);
            if (hit > 0) return hit;
            if (hit == -1) {
                reset_state();
                srv_cached_toks.clear();
            }
            return 0;
        };

        auto parse_req_effort = [&](const nlohmann::json& j) -> float {
            float e = thinking_effort;
            if (j.contains("thinking_effort")) {
                if (j["thinking_effort"].is_string()) e = parse_thinking_effort(j["thinking_effort"].get<std::string>());
                else if (j["thinking_effort"].is_number()) e = parse_thinking_effort(std::to_string(j["thinking_effort"].get<float>()));
            } else if (j.contains("reasoning_effort")) {
                if (j["reasoning_effort"].is_string()) e = parse_thinking_effort(j["reasoning_effort"].get<std::string>());
                else if (j["reasoning_effort"].is_number()) e = parse_thinking_effort(std::to_string(j["reasoning_effort"].get<float>()));
            } else if (j.contains("reasoning") && j["reasoning"].is_object() && j["reasoning"].contains("effort")) {
                const auto& re = j["reasoning"]["effort"];
                if (re.is_string()) e = parse_thinking_effort(re.get<std::string>());
                else if (re.is_number()) e = parse_thinking_effort(std::to_string(re.get<float>()));
            }
            return e;
        };

        auto log_http = [&](const char* ep, int prompt_sz, int cached_prefix, int new_prompt_n, double pf_s,
                            int gen_count, double dc_s, int sp_dr, int sp_ac, int n_tc, bool from_disk, bool from_rollback = false) {
            char line[512];
            const char* ctag = from_disk ? "/disk" : (from_rollback ? "/rollback" : "");
            int n = std::snprintf(line, sizeof(line),
                "[HTTP %s] prompt=%d (cached=%d%s, new=%d, %.0f ms, %.1f tok/s) gen=%d (%.0f ms, %.1f tok/s)",
                ep, prompt_sz, cached_prefix, ctag, new_prompt_n,
                pf_s * 1000.0, new_prompt_n / std::max(1e-6, pf_s),
                gen_count, dc_s * 1000.0, gen_count / std::max(1e-6, dc_s));
            if (use_draft && sp_dr > 0 && n < (int)sizeof(line))
                n += std::snprintf(line + n, sizeof(line) - n, " spec=%.0f%% (%d/%d)", 100.0 * sp_ac / sp_dr, sp_ac, sp_dr);
            if (n_tc > 0 && n < (int)sizeof(line))
                n += std::snprintf(line + n, sizeof(line) - n, " tools=%d", n_tc);
            if (n < (int)sizeof(line))
                std::snprintf(line + n, sizeof(line) - n, " total=%.0f ms\n", (pf_s + dc_s) * 1000.0);
            std::fputs(line, stdout);
            std::fflush(stdout);
            if (dbg_fp) {
                std::fputs(line, dbg_fp);
                std::fflush(dbg_fp);
            }
        };

        auto build_chat_tc_json = [](const std::vector<ParsedToolCall>& tcs) {
            nlohmann::json arr = nlohmann::json::array();
            for (const auto& tc : tcs) {
                arr.push_back({
                    {"id", tc.id},
                    {"type", "function"},
                    {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}
                });
            }
            return arr;
        };

        while (true) {
            sock_t cli = accept(srv, nullptr, nullptr);
            if (cli == BAD_SOCK) continue;
            std::string req;
            char buf[4096];
            size_t hdr_end = std::string::npos;
            while (true) {
                int nr = static_cast<int>(recv(cli, buf, sizeof(buf), 0));
                if (nr <= 0) break;
                req.append(buf, nr);
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) break;
                if (req.size() > 65536) break;
            }
            if (hdr_end == std::string::npos) { sock_close(cli); continue; }
            std::string hdrs = req.substr(0, hdr_end);
            size_t clen = 0;
            {
                std::string low = to_lower_str(hdrs);
                auto p = low.find("content-length:");
                if (p != std::string::npos) clen = static_cast<size_t>(std::strtoull(hdrs.c_str() + p + 15, nullptr, 10));
            }
            size_t body_off = hdr_end + 4;
            while (req.size() < body_off + clen) {
                int nr = static_cast<int>(recv(cli, buf, sizeof(buf), 0));
                if (nr <= 0) break;
                req.append(buf, nr);
            }
            std::string method, path;
            {
                std::istringstream iss(hdrs);
                iss >> method >> path;
            }
            auto qpos = path.find('?');
            if (qpos != std::string::npos) path = path.substr(0, qpos);

            auto send_json = [&](int code, const char* status, const std::string& body) {
                if (debug_log && code >= 400) {
                    dbg_log("ERR", std::to_string(code) + " " + status + " " + method + " " + path + " body=" + body);
                }
                std::string resp = "HTTP/1.1 " + std::to_string(code) + " " + status +
                    "\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\n"
                    "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                send_str(cli, resp);
            };
            if (debug_log && method != "OPTIONS") {
                std::string raw_b = (req.size() >= body_off + clen) ? req.substr(body_off, clen) : req.substr(body_off);
                dbg_log("REQ", method + " " + path + "\n--- headers ---\n" + hdrs + "\n--- body (" + std::to_string(raw_b.size()) + " B) ---\n" + raw_b);
            }

            if (method == "OPTIONS") {
                send_str(cli, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n");
            } else if (method == "GET" && (path == "/health" || path == "/v1/health")) {
                nlohmann::json hj = {
                    {"status", "ok"},
                    {"model", "neutrino-2"},
                    {"cache_entries", pcache.entries.size()},
                    {"cache_ram_mb", pcache.ram_used / 1048576.0}
                };
                send_json(200, "OK", hj.dump());
            } else if (method == "GET" && path == "/v1/models") {
                send_json(200, "OK", "{\"object\":\"list\",\"data\":[{\"id\":\"neutrino-2\",\"object\":\"model\",\"owned_by\":\"fermion-research\"}]}");
            } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
                std::string body = (req.size() >= body_off + clen) ? req.substr(body_off, clen) : req.substr(body_off);
                try {
                    auto j = nlohmann::json::parse(body);
                    ++req_seq;
                    float req_think = parse_req_effort(j);
                    int req_think_budget = (thinking_budget_arg >= 0) ? thinking_budget_arg : default_thinking_budget(req_think);
                    if (j.contains("thinking_budget") && j["thinking_budget"].is_number_integer()) {
                        req_think_budget = std::max(0, j["thinking_budget"].get<int>());
                    }
                    SampleParams req_sp = parse_req_sample_params(j, def_sp);
                    std::string tc_mode, tc_fn;
                    parse_tool_choice(j, tc_mode, tc_fn);
                    const nlohmann::json* tools_ptr = (j.contains("tools") && j["tools"].is_array() && !j["tools"].empty()) ? &j["tools"] : nullptr;
                    const bool tools_active = (tools_ptr && tc_mode != "none");
                    bool loop_nudge = tools_active && j.contains("messages") && detect_history_tool_loop(j["messages"]);
                    auto stop_seqs = extract_stop_seqs(j);

                    std::string formatted = j.contains("messages")
                        ? format_openai_messages(j["messages"], req_think, tools_ptr, tc_mode, tc_fn, loop_nudge)
                        : format_chat_prompt(j.value("prompt", ""), req_think);
                    int req_max = json_int_opt(j, "max_tokens", json_int_opt(j, "max_completion_tokens", max_tokens));
                    bool stream = json_bool_opt(j, "stream", false);
                    auto p_ids = tok.encode(formatted);
                    if (static_cast<int>(p_ids.size()) + 4 >= max_seq) {
                        send_json(400, "Bad Request", "{\"error\":\"prompt exceeds max_seq\"}");
                        sock_close(cli);
                        continue;
                    }
                    int limit = std::max(1, std::min(req_max, max_seq - static_cast<int>(p_ids.size()) - 1));
                    bool from_disk = false, from_rollback = false;
                    int cached_prefix = restore_prefix_for_req(p_ids, from_disk, from_rollback, loop_nudge);
                    if (loop_nudge && cached_prefix > 0 && !srv_cached_toks.empty() && pcache.rb_toks.empty()) {
                        pcache.save_local_rollback(srv_cached_toks, use_gpu, cu, st, gd, cpu_eng);
                    }
                    std::vector<int> turn_in(p_ids.begin() + cached_prefix, p_ids.end());

                    ServeTurnParser::SecState init_st = ServeTurnParser::SEC_NONE;
                    std::string init_tn;
                    if (req_think <= 0.0f && tools_active && tc_mode == "function" && !tc_fn.empty()) {
                        init_st = ServeTurnParser::SEC_TOOL_JSON;
                        init_tn = tc_fn;
                    } else if (req_think <= 0.0f && !tools_active) {
                        init_st = ServeTurnParser::SEC_TEXT;
                    }
                    ServeTurnParser parser;
                    parser.init(false, tools_active, init_st, init_tn, stop_seqs, req_seq);

                    std::string req_id = "chatcmpl-n2-" + std::to_string(req_seq);
                    double pf_s = 0.0, dc_s = 0.0;
                    int gen_count = 0, end_pos = 0, last_fed_tok = -1, sp_dr = 0, sp_ac = 0;
                    std::vector<int> recent_toks;
                    std::string raw_gen;
                    const int new_prompt_n = static_cast<int>(turn_in.size());
                    const bool allow_multi = (req_think > 0.0f || tools_active);
                    if (debug_log) {
                        std::ostringstream ps;
                        ps << "id=" << req_id << " prompt_tokens=" << p_ids.size()
                           << " cached=" << cached_prefix << (from_disk ? "/disk" : (from_rollback ? "/rollback" : ""))
                           << " rb_mb=" << (pcache.rb_blob.size() / 1048576.0)
                           << " new=" << new_prompt_n << " limit=" << limit << " stream=" << (stream ? 1 : 0)
                           << " temp=" << req_sp.temp << " top_p=" << req_sp.top_p << " min_p=" << req_sp.min_p
                           << " think=" << req_think << " think_budget=" << req_think_budget
                           << " tools=" << (tools_active ? 1 : 0) << " tc_mode=" << tc_mode
                           << " loop_nudge=" << (loop_nudge ? 1 : 0)
                           << "\n--- formatted prompt ---\n" << formatted;
                        dbg_log("CHAT_PROMPT", ps.str());
                    }

                    if (stream) {
                        send_str(cli, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
                        parser.on_text = [&](const std::string& txt) {
                            nlohmann::json ev = {
                                {"id", req_id}, {"object", "chat.completion.chunk"}, {"model", "neutrino-2"},
                                {"choices", {{{"index", 0}, {"delta", {{"content", txt}}}, {"finish_reason", nullptr}}}}
                            };
                            return send_str(cli, "data: " + ev.dump() + "\n\n");
                        };
                        parser.on_reasoning = [&](const std::string& txt) {
                            nlohmann::json ev = {
                                {"id", req_id}, {"object", "chat.completion.chunk"}, {"model", "neutrino-2"},
                                {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", txt}}}, {"finish_reason", nullptr}}}}
                            };
                            return send_str(cli, "data: " + ev.dump() + "\n\n");
                        };
                        parser.on_tool_call = [&](int idx, const ParsedToolCall& tc) {
                            nlohmann::json tc_item = {
                                {"index", idx}, {"id", tc.id}, {"type", "function"},
                                {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}
                            };
                            nlohmann::json ev = {
                                {"id", req_id}, {"object", "chat.completion.chunk"}, {"model", "neutrino-2"},
                                {"choices", {{{"index", 0}, {"delta", {{"tool_calls", nlohmann::json::array({tc_item})}}}, {"finish_reason", nullptr}}}}
                            };
                            return send_str(cli, "data: " + ev.dump() + "\n\n");
                        };
                        run_chat_turn(cached_prefix, turn_in, limit, req_sp, req_think > 0.0f, req_think_budget,
                            recent_toks, last_fed_tok, &srv_cached_toks,
                            [&](int tid, const std::string& piece) {
                                if (debug_log) { raw_gen += "["; raw_gen += std::to_string(tid); raw_gen += "]"; raw_gen += piece; }
                                return parser.feed(tid, piece);
                            },
                            pf_s, dc_s, gen_count, end_pos, &sp_dr, &sp_ac,
                            {},
                            allow_multi);
                        parser.flush();
                        feed_closing_end_msg(end_pos, last_fed_tok, &srv_cached_toks, true);
                        if (!loop_nudge) pcache.save_snapshot(srv_cached_toks, use_gpu, cu, st, gd, cpu_eng);
                        const char* finish_r = !parser.tool_calls.empty() ? "tool_calls" : (gen_count >= limit && !parser.stopped_by_seq ? "length" : "stop");
                        if (debug_log) {
                            dbg_log("CHAT_OUT", "id=" + req_id + " finish=" + finish_r +
                                "\n--- raw_gen ---\n" + raw_gen +
                                "\n--- reasoning ---\n" + parser.full_reasoning +
                                "\n--- text ---\n" + parser.full_text +
                                "\n--- tool_calls ---\n" + build_chat_tc_json(parser.tool_calls).dump());
                        }
                        nlohmann::json fin = {
                            {"id", req_id}, {"object", "chat.completion.chunk"}, {"model", "neutrino-2"},
                            {"choices", {{{"index", 0}, {"delta", nlohmann::json::object()}, {"finish_reason", finish_r}}}},
                            {"usage", {{"prompt_tokens", static_cast<int>(p_ids.size())}, {"completion_tokens", gen_count}, {"total_tokens", static_cast<int>(p_ids.size()) + gen_count}}},
                            {"timings", make_timings(new_prompt_n, cached_prefix, pf_s, gen_count, dc_s, use_draft, sp_dr, sp_ac, from_disk, from_rollback)}
                        };
                        send_str(cli, "data: " + fin.dump() + "\n\ndata: [DONE]\n\n");
                    } else {
                        run_chat_turn(cached_prefix, turn_in, limit, req_sp, req_think > 0.0f, req_think_budget,
                            recent_toks, last_fed_tok, &srv_cached_toks,
                            [&](int tid, const std::string& piece) {
                                if (debug_log) { raw_gen += "["; raw_gen += std::to_string(tid); raw_gen += "]"; raw_gen += piece; }
                                return parser.feed(tid, piece);
                            },
                            pf_s, dc_s, gen_count, end_pos, &sp_dr, &sp_ac,
                            {},
                            allow_multi);
                        parser.flush();
                        feed_closing_end_msg(end_pos, last_fed_tok, &srv_cached_toks, true);
                        if (!loop_nudge) pcache.save_snapshot(srv_cached_toks, use_gpu, cu, st, gd, cpu_eng);
                        nlohmann::json msg = {{"role", "assistant"}};
                        if (!parser.tool_calls.empty()) {
                            msg["content"] = parser.full_text.empty() ? nlohmann::json(nullptr) : nlohmann::json(parser.full_text);
                            msg["tool_calls"] = build_chat_tc_json(parser.tool_calls);
                        } else {
                            msg["content"] = parser.full_text;
                        }
                        if (!parser.full_reasoning.empty()) msg["reasoning_content"] = parser.full_reasoning;
                        const char* finish_r = !parser.tool_calls.empty() ? "tool_calls" : (gen_count >= limit && !parser.stopped_by_seq ? "length" : "stop");
                        if (debug_log) {
                            dbg_log("CHAT_OUT", "id=" + req_id + " finish=" + finish_r +
                                "\n--- raw_gen ---\n" + raw_gen +
                                "\n--- reasoning ---\n" + parser.full_reasoning +
                                "\n--- text ---\n" + parser.full_text +
                                "\n--- tool_calls ---\n" + build_chat_tc_json(parser.tool_calls).dump());
                        }
                        nlohmann::json resp = {
                            {"id", req_id}, {"object", "chat.completion"}, {"model", "neutrino-2"},
                            {"choices", {{{"index", 0}, {"message", msg}, {"finish_reason", finish_r}}}},
                            {"usage", {{"prompt_tokens", static_cast<int>(p_ids.size())}, {"completion_tokens", gen_count}, {"total_tokens", static_cast<int>(p_ids.size()) + gen_count}}},
                            {"timings", make_timings(new_prompt_n, cached_prefix, pf_s, gen_count, dc_s, use_draft, sp_dr, sp_ac, from_disk, from_rollback)}
                        };
                        send_json(200, "OK", resp.dump());
                    }
                    log_http("chat", static_cast<int>(p_ids.size()), cached_prefix, new_prompt_n, pf_s, gen_count, dc_s, sp_dr, sp_ac, static_cast<int>(parser.tool_calls.size()), from_disk, from_rollback);
                } catch (const std::exception& ex) {
                    nlohmann::json err = {{"error", ex.what()}};
                    send_json(400, "Bad Request", err.dump());
                }
            } else if (method == "POST" && (path == "/v1/completions" || path == "/completions")) {
                std::string body = (req.size() >= body_off + clen) ? req.substr(body_off, clen) : req.substr(body_off);
                try {
                    auto j = nlohmann::json::parse(body);
                    ++req_seq;
                    std::string prompt_str;
                    if (j.contains("prompt")) {
                        if (j["prompt"].is_string()) prompt_str = j["prompt"].get<std::string>();
                        else if (j["prompt"].is_array() && !j["prompt"].empty() && j["prompt"][0].is_string()) prompt_str = j["prompt"][0].get<std::string>();
                    }
                    SampleParams req_sp = parse_req_sample_params(j, def_sp);
                    auto stop_seqs = extract_stop_seqs(j);
                    int req_max = json_int_opt(j, "max_tokens", max_tokens);
                    bool stream = json_bool_opt(j, "stream", false);
                    auto p_ids = tok.encode(prompt_str);
                    if (p_ids.empty()) p_ids.push_back(tok.eos_id);
                    if (static_cast<int>(p_ids.size()) + 4 >= max_seq) {
                        send_json(400, "Bad Request", "{\"error\":\"prompt exceeds max_seq\"}");
                        sock_close(cli);
                        continue;
                    }
                    int limit = std::max(1, std::min(req_max, max_seq - static_cast<int>(p_ids.size()) - 1));
                    bool from_disk = false, from_rollback = false;
                    int cached_prefix = restore_prefix_for_req(p_ids, from_disk, from_rollback, false);
                    std::vector<int> turn_in(p_ids.begin() + cached_prefix, p_ids.end());

                    ServeTurnParser parser;
                    parser.init(true, false, ServeTurnParser::SEC_TEXT, "", stop_seqs, req_seq);
                    std::string req_id = "cmpl-n2-" + std::to_string(req_seq);
                    double pf_s = 0.0, dc_s = 0.0;
                    int gen_count = 0, end_pos = 0, last_fed_tok = -1, sp_dr = 0, sp_ac = 0;
                    std::vector<int> recent_toks;
                    std::string raw_gen;
                    const int new_prompt_n = static_cast<int>(turn_in.size());
                    if (debug_log) {
                        std::ostringstream ps;
                        ps << "id=" << req_id << " prompt_tokens=" << p_ids.size()
                           << " cached=" << cached_prefix << (from_disk ? "/disk" : "")
                           << " new=" << new_prompt_n << " limit=" << limit << " stream=" << (stream ? 1 : 0)
                           << " temp=" << req_sp.temp << " top_p=" << req_sp.top_p << " min_p=" << req_sp.min_p
                           << "\n--- formatted prompt ---\n" << prompt_str;
                        dbg_log("CMPL_PROMPT", ps.str());
                    }

                    if (stream) {
                        send_str(cli, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
                        parser.on_text = [&](const std::string& txt) {
                            nlohmann::json ev = {
                                {"id", req_id}, {"object", "text_completion"}, {"model", "neutrino-2"},
                                {"choices", {{{"index", 0}, {"text", txt}, {"finish_reason", nullptr}}}}
                            };
                            return send_str(cli, "data: " + ev.dump() + "\n\n");
                        };
                        run_chat_turn(cached_prefix, turn_in, limit, req_sp, true, 0,
                            recent_toks, last_fed_tok, &srv_cached_toks,
                            [&](int tid, const std::string& piece) {
                                if (debug_log) { raw_gen += "["; raw_gen += std::to_string(tid); raw_gen += "]"; raw_gen += piece; }
                                return parser.feed(tid, piece);
                            },
                            pf_s, dc_s, gen_count, end_pos, &sp_dr, &sp_ac,
                            {},
                            true);
                        parser.flush();
                        pcache.save_snapshot(srv_cached_toks, use_gpu, cu, st, gd, cpu_eng);
                        const char* finish_r = (gen_count >= limit && !parser.stopped_by_seq) ? "length" : "stop";
                        if (debug_log) {
                            dbg_log("CMPL_OUT", "id=" + req_id + " finish=" + finish_r +
                                "\n--- raw_gen ---\n" + raw_gen +
                                "\n--- text ---\n" + parser.full_text);
                        }
                        nlohmann::json fin = {
                            {"id", req_id}, {"object", "text_completion"}, {"model", "neutrino-2"},
                            {"choices", {{{"index", 0}, {"text", ""}, {"finish_reason", finish_r}}}},
                            {"usage", {{"prompt_tokens", static_cast<int>(p_ids.size())}, {"completion_tokens", gen_count}, {"total_tokens", static_cast<int>(p_ids.size()) + gen_count}}},
                            {"timings", make_timings(new_prompt_n, cached_prefix, pf_s, gen_count, dc_s, use_draft, sp_dr, sp_ac, from_disk, from_rollback)}
                        };
                        send_str(cli, "data: " + fin.dump() + "\n\ndata: [DONE]\n\n");
                    } else {
                        run_chat_turn(cached_prefix, turn_in, limit, req_sp, true, 0,
                            recent_toks, last_fed_tok, &srv_cached_toks,
                            [&](int tid, const std::string& piece) {
                                if (debug_log) { raw_gen += "["; raw_gen += std::to_string(tid); raw_gen += "]"; raw_gen += piece; }
                                return parser.feed(tid, piece);
                            },
                            pf_s, dc_s, gen_count, end_pos, &sp_dr, &sp_ac,
                            {},
                            true);
                        parser.flush();
                        pcache.save_snapshot(srv_cached_toks, use_gpu, cu, st, gd, cpu_eng);
                        const char* finish_r = (gen_count >= limit && !parser.stopped_by_seq) ? "length" : "stop";
                        if (debug_log) {
                            dbg_log("CMPL_OUT", "id=" + req_id + " finish=" + finish_r +
                                "\n--- raw_gen ---\n" + raw_gen +
                                "\n--- text ---\n" + parser.full_text);
                        }
                        nlohmann::json resp = {
                            {"id", req_id}, {"object", "text_completion"}, {"model", "neutrino-2"},
                            {"choices", {{{"index", 0}, {"text", parser.full_text}, {"finish_reason", finish_r}}}},
                            {"usage", {{"prompt_tokens", static_cast<int>(p_ids.size())}, {"completion_tokens", gen_count}, {"total_tokens", static_cast<int>(p_ids.size()) + gen_count}}},
                            {"timings", make_timings(new_prompt_n, cached_prefix, pf_s, gen_count, dc_s, use_draft, sp_dr, sp_ac, from_disk, from_rollback)}
                        };
                        send_json(200, "OK", resp.dump());
                    }
                    log_http("cmpl", static_cast<int>(p_ids.size()), cached_prefix, new_prompt_n, pf_s, gen_count, dc_s, sp_dr, sp_ac, 0, from_disk, from_rollback);
                } catch (const std::exception& ex) {
                    nlohmann::json err = {{"error", ex.what()}};
                    send_json(400, "Bad Request", err.dump());
                }
            } else if (method == "POST" && (path == "/v1/responses" || path == "/responses")) {
                std::string body = (req.size() >= body_off + clen) ? req.substr(body_off, clen) : req.substr(body_off);
                try {
                    auto j = nlohmann::json::parse(body);
                    ++req_seq;
                    float req_think = parse_req_effort(j);
                    int req_think_budget = (thinking_budget_arg >= 0) ? thinking_budget_arg : default_thinking_budget(req_think);
                    SampleParams req_sp = parse_req_sample_params(j, def_sp);
                    std::string tc_mode, tc_fn;
                    parse_tool_choice(j, tc_mode, tc_fn);
                    const nlohmann::json* tools_ptr = (j.contains("tools") && j["tools"].is_array() && !j["tools"].empty()) ? &j["tools"] : nullptr;
                    const bool tools_active = (tools_ptr && tc_mode != "none");
                    auto stop_seqs = extract_stop_seqs(j);

                    nlohmann::json msgs = nlohmann::json::array();
                    if (j.contains("instructions") && j["instructions"].is_string() && !j["instructions"].get<std::string>().empty()) {
                        msgs.push_back({{"role", "system"}, {"content", j["instructions"].get<std::string>()}});
                    }
                    std::unordered_map<std::string, std::string> call_id_to_name;
                    if (j.contains("input")) {
                        const auto& inp = j["input"];
                        if (inp.is_string()) {
                            msgs.push_back({{"role", "user"}, {"content", inp.get<std::string>()}});
                        } else if (inp.is_array()) {
                            for (const auto& item : inp) {
                                if (item.is_string()) {
                                    msgs.push_back({{"role", "user"}, {"content", item.get<std::string>()}});
                                    continue;
                                }
                                if (!item.is_object()) continue;
                                std::string itype = item.value("type", "message");
                                if (itype == "function_call") {
                                    std::string cid = item.value("call_id", item.value("id", "call_1"));
                                    std::string fn_nm = item.value("name", "");
                                    std::string fn_args = item.contains("arguments") ? (item["arguments"].is_string() ? item["arguments"].get<std::string>() : item["arguments"].dump()) : "{}";
                                    if (!fn_nm.empty()) call_id_to_name[cid] = fn_nm;
                                    msgs.push_back({
                                        {"role", "assistant"},
                                        {"content", nullptr},
                                        {"tool_calls", {{{"id", cid}, {"type", "function"}, {"function", {{"name", fn_nm}, {"arguments", fn_args}}}}}}
                                    });
                                } else if (itype == "function_call_output") {
                                    std::string cid = item.value("call_id", "");
                                    std::string out_s = item.contains("output") ? (item["output"].is_string() ? item["output"].get<std::string>() : item["output"].dump()) : "";
                                    nlohmann::json tm = {{"role", "tool"}, {"tool_call_id", cid}, {"content", out_s}};
                                    auto it = call_id_to_name.find(cid);
                                    if (it != call_id_to_name.end()) tm["name"] = it->second;
                                    msgs.push_back(std::move(tm));
                                } else {
                                    nlohmann::json mm = {{"role", item.value("role", "user")}};
                                    if (item.contains("content")) mm["content"] = item["content"];
                                    msgs.push_back(std::move(mm));
                                }
                            }
                        }
                    }
                    bool loop_nudge = tools_active && detect_history_tool_loop(msgs);
                    std::string formatted = format_openai_messages(msgs, req_think, tools_ptr, tc_mode, tc_fn, loop_nudge);
                    int req_max = json_int_opt(j, "max_output_tokens", json_int_opt(j, "max_tokens", max_tokens));
                    bool stream = json_bool_opt(j, "stream", false);
                    auto p_ids = tok.encode(formatted);
                    if (static_cast<int>(p_ids.size()) + 4 >= max_seq) {
                        send_json(400, "Bad Request", "{\"error\":\"prompt exceeds max_seq\"}");
                        sock_close(cli);
                        continue;
                    }
                    int limit = std::max(1, std::min(req_max, max_seq - static_cast<int>(p_ids.size()) - 1));
                    bool from_disk = false, from_rollback = false;
                    int cached_prefix = restore_prefix_for_req(p_ids, from_disk, from_rollback, loop_nudge);
                    if (loop_nudge && cached_prefix > 0 && !srv_cached_toks.empty() && pcache.rb_toks.empty()) {
                        pcache.save_local_rollback(srv_cached_toks, use_gpu, cu, st, gd, cpu_eng);
                    }
                    std::vector<int> turn_in(p_ids.begin() + cached_prefix, p_ids.end());

                    ServeTurnParser::SecState init_st = ServeTurnParser::SEC_NONE;
                    std::string init_tn;
                    if (req_think <= 0.0f && tools_active && tc_mode == "function" && !tc_fn.empty()) {
                        init_st = ServeTurnParser::SEC_TOOL_JSON;
                        init_tn = tc_fn;
                    } else if (req_think <= 0.0f && !tools_active) {
                        init_st = ServeTurnParser::SEC_TEXT;
                    }
                    ServeTurnParser parser;
                    parser.init(false, tools_active, init_st, init_tn, stop_seqs, req_seq);

                    std::string resp_id = "resp_n2_" + std::to_string(req_seq);
                    double pf_s = 0.0, dc_s = 0.0;
                    int gen_count = 0, end_pos = 0, last_fed_tok = -1, sp_dr = 0, sp_ac = 0;
                    std::vector<int> recent_toks;
                    std::string raw_gen;
                    const int new_prompt_n = static_cast<int>(turn_in.size());
                    const bool allow_multi = (req_think > 0.0f || tools_active);
                    if (debug_log) {
                        std::ostringstream ps;
                        ps << "id=" << resp_id << " prompt_tokens=" << p_ids.size()
                           << " cached=" << cached_prefix << (from_disk ? "/disk" : (from_rollback ? "/rollback" : ""))
                           << " rb_mb=" << (pcache.rb_blob.size() / 1048576.0)
                           << " new=" << new_prompt_n << " limit=" << limit << " stream=" << (stream ? 1 : 0)
                           << " temp=" << req_sp.temp << " top_p=" << req_sp.top_p << " min_p=" << req_sp.min_p
                           << " think=" << req_think << " think_budget=" << req_think_budget
                           << " tools=" << (tools_active ? 1 : 0) << " tc_mode=" << tc_mode
                           << " loop_nudge=" << (loop_nudge ? 1 : 0)
                           << "\n--- formatted prompt ---\n" << formatted;
                        dbg_log("RESP_PROMPT", ps.str());
                    }

                    auto build_resp_obj = [&](const std::string& status_s) {
                        nlohmann::json output = nlohmann::json::array();
                        if (!parser.full_reasoning.empty()) {
                            output.push_back({
                                {"id", "rs_n2_" + std::to_string(req_seq)},
                                {"type", "reasoning"},
                                {"summary", {{{"type", "summary_text"}, {"text", parser.full_reasoning}}}}
                            });
                        }
                        if (!parser.full_text.empty() || parser.tool_calls.empty()) {
                            output.push_back({
                                {"id", "msg_n2_" + std::to_string(req_seq)},
                                {"type", "message"},
                                {"role", "assistant"},
                                {"status", "completed"},
                                {"content", {{{"type", "output_text"}, {"text", parser.full_text}, {"annotations", nlohmann::json::array()}}}}
                            });
                        }
                        for (const auto& tc : parser.tool_calls) {
                            output.push_back({
                                {"id", "fc_" + tc.id},
                                {"type", "function_call"},
                                {"call_id", tc.id},
                                {"name", tc.name},
                                {"arguments", tc.arguments},
                                {"status", "completed"}
                            });
                        }
                        return nlohmann::json{
                            {"id", resp_id}, {"object", "response"}, {"status", status_s}, {"model", "neutrino-2"},
                            {"output", output}, {"output_text", parser.full_text},
                            {"usage", {{"input_tokens", static_cast<int>(p_ids.size())}, {"output_tokens", gen_count}, {"total_tokens", static_cast<int>(p_ids.size()) + gen_count}}},
                            {"timings", make_timings(new_prompt_n, cached_prefix, pf_s, gen_count, dc_s, use_draft, sp_dr, sp_ac, from_disk)}
                        };
                    };

                    if (stream) {
                        send_str(cli, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
                        auto send_ev = [&](const char* ev_name, const nlohmann::json& data) {
                            return send_str(cli, std::string("event: ") + ev_name + "\ndata: " + data.dump() + "\n\n");
                        };
                        send_ev("response.created", {{"type", "response.created"}, {"response", {{"id", resp_id}, {"object", "response"}, {"status", "in_progress"}, {"model", "neutrino-2"}}}});
                        parser.on_text = [&](const std::string& txt) {
                            return send_ev("response.output_text.delta", {{"type", "response.output_text.delta"}, {"delta", txt}});
                        };
                        parser.on_reasoning = [&](const std::string& txt) {
                            return send_ev("response.reasoning_summary_text.delta", {{"type", "response.reasoning_summary_text.delta"}, {"delta", txt}});
                        };
                        parser.on_tool_call = [&](int idx, const ParsedToolCall& tc) {
                            return send_ev("response.output_item.done", {
                                {"type", "response.output_item.done"},
                                {"output_index", idx},
                                {"item", {{"id", "fc_" + tc.id}, {"type", "function_call"}, {"call_id", tc.id}, {"name", tc.name}, {"arguments", tc.arguments}, {"status", "completed"}}}
                            });
                        };
                        run_chat_turn(cached_prefix, turn_in, limit, req_sp, req_think > 0.0f, req_think_budget,
                            recent_toks, last_fed_tok, &srv_cached_toks,
                            [&](int tid, const std::string& piece) {
                                if (debug_log) { raw_gen += "["; raw_gen += std::to_string(tid); raw_gen += "]"; raw_gen += piece; }
                                return parser.feed(tid, piece);
                            },
                            pf_s, dc_s, gen_count, end_pos, &sp_dr, &sp_ac,
                            {},
                            allow_multi);
                        parser.flush();
                        feed_closing_end_msg(end_pos, last_fed_tok, &srv_cached_toks, true);
                        if (!loop_nudge) pcache.save_snapshot(srv_cached_toks, use_gpu, cu, st, gd, cpu_eng);
                        if (debug_log) {
                            dbg_log("RESP_OUT", "id=" + resp_id + " finish=completed" +
                                "\n--- raw_gen ---\n" + raw_gen +
                                "\n--- reasoning ---\n" + parser.full_reasoning +
                                "\n--- text ---\n" + parser.full_text +
                                "\n--- tool_calls ---\n" + build_chat_tc_json(parser.tool_calls).dump());
                        }
                        send_ev("response.completed", {{"type", "response.completed"}, {"response", build_resp_obj("completed")}});
                    } else {
                        run_chat_turn(cached_prefix, turn_in, limit, req_sp, req_think > 0.0f, req_think_budget,
                            recent_toks, last_fed_tok, &srv_cached_toks,
                            [&](int tid, const std::string& piece) {
                                if (debug_log) { raw_gen += "["; raw_gen += std::to_string(tid); raw_gen += "]"; raw_gen += piece; }
                                return parser.feed(tid, piece);
                            },
                            pf_s, dc_s, gen_count, end_pos, &sp_dr, &sp_ac,
                            {},
                            allow_multi);
                        parser.flush();
                        feed_closing_end_msg(end_pos, last_fed_tok, &srv_cached_toks, true);
                        if (!loop_nudge) pcache.save_snapshot(srv_cached_toks, use_gpu, cu, st, gd, cpu_eng);
                        if (debug_log) {
                            dbg_log("RESP_OUT", "id=" + resp_id + " finish=completed" +
                                "\n--- raw_gen ---\n" + raw_gen +
                                "\n--- reasoning ---\n" + parser.full_reasoning +
                                "\n--- text ---\n" + parser.full_text +
                                "\n--- tool_calls ---\n" + build_chat_tc_json(parser.tool_calls).dump());
                        }
                        send_json(200, "OK", build_resp_obj("completed").dump());
                    }
                    log_http("resp", static_cast<int>(p_ids.size()), cached_prefix, new_prompt_n, pf_s, gen_count, dc_s, sp_dr, sp_ac, static_cast<int>(parser.tool_calls.size()), from_disk, from_rollback);
                } catch (const std::exception& ex) {
                    nlohmann::json err = {{"error", ex.what()}};
                    send_json(400, "Bad Request", err.dump());
                }
            } else {
                send_json(404, "Not Found", "{\"error\":\"not found\"}");
            }
            sock_close(cli);
        }
        if (dbg_fp) std::fclose(dbg_fp);
        sock_close(srv);
        destroy_graphs();
        return 0;
    }

    // One-shot mode
    const int n_prompt = static_cast<int>(oneshot_ids.size());
    const bool oneshot_cpu_sample = def_sp.needs_sampling();
    const size_t oneshot_recent_cap = static_cast<size_t>(std::max({256, def_sp.repeat_last_n, def_sp.dry_penalty_last_n}));
    std::vector<int> oneshot_recent;
    auto push_oneshot_recent = [&](int t) {
        if (t >= 0 && t < 199998) {
            oneshot_recent.push_back(t);
            if (oneshot_recent.size() > oneshot_recent_cap) {
                oneshot_recent.erase(oneshot_recent.begin(), oneshot_recent.begin() + static_cast<std::ptrdiff_t>(oneshot_recent.size() - oneshot_recent_cap));
            }
        }
    };
    if (!use_gpu) {
        auto pf0 = std::chrono::steady_clock::now();
        std::vector<float> h_final(HIDDEN);
        std::vector<float> h_logits;
        int next_tok = -1;
        for (int off = 0; off < n_prompt; off += prefill_chunk) {
            int chunk = std::min(prefill_chunk, n_prompt - off);
            bool is_last = (off + chunk == n_prompt);
            auto ck0 = std::chrono::steady_clock::now();
            std::vector<float> h_chunk(static_cast<size_t>(chunk) * HIDDEN);
            std::vector<float> taps_chunk(use_draft ? static_cast<size_t>(chunk) * 4 * HIDDEN : 0);
            cpu_eng.forward_batch(wf, oneshot_ids.data() + off, off, chunk, is_last || use_draft, h_chunk.data(), use_draft ? taps_chunk.data() : nullptr, nullptr);
            if (use_draft) cpu_eng.draft.append_ctx_batch(df, taps_chunk.data(), off, chunk);
            if (is_last) next_tok = sample_cpu_vec(h_chunk.data() + static_cast<size_t>(chunk - 1) * HIDDEN, def_sp, h_logits, &oneshot_recent);
            double ck_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ck0).count();
            if (n_prompt > prefill_chunk) {
                std::printf("[Prefill] chunk %d..%d / %d (%.2f s, %.2f tok/s)\n", off, off + chunk, n_prompt, ck_s, chunk / std::max(1e-6, ck_s));
                std::fflush(stdout);
            }
        }
        double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pf0).count();
        std::printf("[Prefill] %d tokens in %.2f s (%.2f tok/s, chunk=%d)\n", n_prompt, pf_s, n_prompt / std::max(1e-6, pf_s), prefill_chunk);
        std::fflush(stdout);

        auto dc0 = std::chrono::steady_clock::now();
        if (!use_draft) {
            int gen_count = 0;
            for (int g = 0; g < max_tokens; ++g) {
                std::printf("[Gen %d] tok=%d text='%s'\n", g, next_tok, tok.decode({next_tok}).c_str());
                std::fflush(stdout);
                ++gen_count;
                if (next_tok == tok.eos_id) break;
                push_oneshot_recent(next_tok);
                if (g + 1 < max_tokens) {
                    cpu_eng.forward_batch(wf, &next_tok, n_prompt + g, 1, true, h_final.data(), nullptr, nullptr);
                    next_tok = sample_cpu_vec(h_final.data(), def_sp, h_logits, &oneshot_recent);
                }
            }
            double dc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - dc0).count();
            std::printf("[Decode] gen=%d in %.2f s (%.2f tok/s)\n", gen_count, dc_s, gen_count / std::max(1e-6, dc_s));
        } else {
            int cur_tok = next_tok;
            int cur_pos = n_prompt;
            int gen_count = 0, total_drafted = 0, total_accepted = 0, rounds = 0;
            double draft_sec = 0.0;
            std::vector<int> drafted;
            std::vector<float> draft_probs;
            std::vector<std::vector<std::pair<int, float>>> draft_dists;
            std::vector<int> rec_tmp;
            while (gen_count < max_tokens) {
                std::printf("[Gen %d] tok=%d text='%s'\n", gen_count, cur_tok, tok.decode({cur_tok}).c_str());
                std::fflush(stdout);
                ++gen_count;
                if (cur_tok == tok.eos_id || gen_count >= max_tokens) break;
                push_oneshot_recent(cur_tok);

                int rem = max_tokens - gen_count;
                int cur_k = std::min(draft_k, rem);
                auto dt0 = std::chrono::steady_clock::now();
                drafted.clear();
                draft_probs.clear();
                draft_dists.clear();
                int dtok = cur_tok;
                rec_tmp = oneshot_recent;
                for (int s = 0; s < cur_k; ++s) {
                    float dprob = 1.0f;
                    std::vector<std::pair<int, float>> ddist;
                    int nxt = draft_step_cpu(wf, df, cpu_eng, emb_norm, dtok, cur_pos + s, s,
                        (draft_p_min > 0.0f || oneshot_cpu_sample) ? &dprob : nullptr,
                        oneshot_cpu_sample ? &ddist : nullptr,
                        oneshot_cpu_sample ? &def_sp : nullptr,
                        oneshot_cpu_sample ? &rng : nullptr,
                        oneshot_cpu_sample ? &rec_tmp : nullptr,
                        draft_p_min > 0.0f);
                    if (draft_p_min > 0.0f && dprob < draft_p_min) break;
                    drafted.push_back(nxt);
                    if (oneshot_cpu_sample) {
                        draft_probs.push_back(std::max(1e-8f, dprob));
                        draft_dists.push_back(std::move(ddist));
                        if (nxt >= 0 && nxt < 199998) rec_tmp.push_back(nxt);
                    }
                    dtok = nxt;
                    if (nxt == tok.eos_id) break;
                }
                draft_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - dt0).count();
                int actual_k = static_cast<int>(drafted.size());
                total_drafted += actual_k;
                ++rounds;

                int M = actual_k + 1;
                std::vector<int> verify_toks(M);
                verify_toks[0] = cur_tok;
                for (int i = 0; i < actual_k; ++i) verify_toks[i + 1] = drafted[i];
                std::vector<float> v_finals(static_cast<size_t>(M) * HIDDEN);
                std::vector<float> v_taps(static_cast<size_t>(M) * 4 * HIDDEN);
                std::vector<n2_cpu::ConvSnapshot> snaps(M);
                for (int i = 0; i < M; ++i) snaps[i].save(cpu_eng.st);

                cpu_eng.forward_batch(wf, verify_toks.data(), cur_pos, M, true, v_finals.data(), v_taps.data(), &snaps);

                int matched = 0;
                bool stopped = false;
                int next_after = 0;
                if (!oneshot_cpu_sample) {
                    std::vector<int> preds(M);
                    cpu_eng.sample_argmax_head_batch(wf, v_finals.data(), M, preds.data());
                    for (int i = 0; i < actual_k; ++i) {
                        if (preds[i] == drafted[i]) {
                            ++matched;
                            ++total_accepted;
                            push_oneshot_recent(drafted[i]);
                            std::printf("[Gen %d] tok=%d text='%s' (drafted)\n", gen_count, drafted[i], tok.decode({drafted[i]}).c_str());
                            std::fflush(stdout);
                            ++gen_count;
                            if (drafted[i] == tok.eos_id || gen_count >= max_tokens) { stopped = true; break; }
                        } else {
                            break;
                        }
                    }
                    next_after = preds[matched];
                } else {
                    std::vector<float> v_logits(static_cast<size_t>(M) * VOCAB_SIZE);
                    cpu_eng.compute_logits_batch(wf, v_finals.data(), M, v_logits.data());
                    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                    std::vector<int> rec_ver = oneshot_recent;
                    bool rejected = false;
                    for (int i = 0; i < actual_k; ++i) {
                        std::vector<std::pair<int, float>> p_dist;
                        int p_tok = sample_probs_cpu(v_logits.data() + static_cast<size_t>(i) * VOCAB_SIZE, VOCAB_SIZE, def_sp, rng, &rec_ver, &p_dist, nullptr, false);
                        (void)p_tok;
                        float p_val = prob_lookup(p_dist, drafted[i]);
                        float q_val = draft_probs[i];
                        if (u01(rng) <= std::min(1.0f, p_val / q_val)) {
                            ++matched;
                            ++total_accepted;
                            if (drafted[i] >= 0 && drafted[i] < 199998) rec_ver.push_back(drafted[i]);
                            push_oneshot_recent(drafted[i]);
                            std::printf("[Gen %d] tok=%d text='%s' (drafted)\n", gen_count, drafted[i], tok.decode({drafted[i]}).c_str());
                            std::fflush(stdout);
                            ++gen_count;
                            if (drafted[i] == tok.eos_id || gen_count >= max_tokens) { stopped = true; break; }
                        } else {
                            next_after = sample_residual_cpu(p_dist, draft_dists[i], rng);
                            rejected = true;
                            break;
                        }
                    }
                    if (!stopped && !rejected) {
                        next_after = sample_logits_cpu(v_logits.data() + static_cast<size_t>(matched) * VOCAB_SIZE, VOCAB_SIZE, def_sp, rng, &rec_ver);
                    }
                }
                if (stopped) break;
                if (matched < actual_k) snaps[matched].restore(cpu_eng.st);
                cpu_eng.draft.append_ctx_batch(df, v_taps.data(), cur_pos, matched + 1);
                cur_pos += matched + 1;
                cur_tok = next_after;
            }
            double dc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - dc0).count();
            std::printf("[Spec] gen=%d rounds=%d drafted=%d accepted=%d (%.1f%%) draft_s=%.2f total_decode_s=%.2f (%.2f tok/s)\n",
                gen_count, rounds, total_drafted, total_accepted,
                total_drafted ? (100.0 * total_accepted / total_drafted) : 0.0,
                draft_sec, dc_s, gen_count / std::max(1e-6, dc_s));
        }
        return 0;
    }

    // GPU one-shot mode
    auto pf0 = std::chrono::steady_clock::now();
    int next_tok = -1;
    std::unordered_map<int, cuda_dyn::CUgraphExec> pf_execs;
    for (int off = 0; off < n_prompt; off += prefill_chunk) {
        int chunk = std::min(prefill_chunk, n_prompt - off);
        bool is_last = (off + chunk == n_prompt);
        ProfAcc pf_pa;
        bool do_pf = (profile && off == 0);
        auto pt0 = std::chrono::steady_clock::now();
        if (can_graph && chunk == prefill_chunk && !is_last && !use_draft) {
            int pf_key = (st.use_mma && chunk >= 16) ? choose_prefill_splits(off + chunk - 1, chunk, st.max_prefill_split) : 1;
            auto& pf_exec = pf_execs[pf_key];
            prep_embed(oneshot_ids.data() + off, off, chunk);
            if (!pf_exec) {
                cuda_dyn::CUgraph g_cap = nullptr;
                cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                forward_gpu_device(off, chunk, false, false, false, nullptr);
                cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                cu.check(cu.api.cuGraphInstantiateWithFlags(&pf_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
            }
            cu.check(cu.api.cuGraphLaunch(pf_exec, cu.stream), "cuGraphLaunch");
        } else {
            forward_gpu(oneshot_ids.data() + off, off, chunk, is_last || use_draft, use_draft, false, do_pf ? &pf_pa : nullptr);
        }
        if (do_pf) {
            cu.sync();
            double pt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pt0).count();
            std::printf("[Profile pf B=%d] forward=%.1f ms (prep=%.1f qkv=%.1f attn=%.1f o=%.1f gate=%.1f gu=%.1f dn=%.1f rest=%.1f)\n",
                chunk, pt_ms, pf_pa.prep, pf_pa.qkv, pf_pa.attn, pf_pa.oproj, pf_pa.gate, pf_pa.gu, pf_pa.dn, pf_pa.rest);
        }
        if (use_draft) gd.append_ctx_batch(cu, d_taps, off, chunk);
        if (is_last) sample_head_gpu(cu, wf, gm, st, d_finals + static_cast<size_t>(chunk - 1) * HIDDEN * sizeof(float), 1, &next_tok, true, &def_sp, &rng, &oneshot_recent);
    }
    for (auto& kv : pf_execs) if (kv.second && cu.api.cuGraphExecDestroy) cu.api.cuGraphExecDestroy(kv.second);
    cu.sync();
    double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pf0).count();
    std::printf("[Prefill] %d tokens in %.2f s (%.2f tok/s, chunk=%d)\n", n_prompt, pf_s, n_prompt / std::max(1e-6, pf_s), prefill_chunk);
    std::fflush(stdout);

    auto dc0 = std::chrono::steady_clock::now();
    if (!use_draft) {
        int gen_count = 0;
        std::vector<float> h_logits;
        if (oneshot_cpu_sample) h_logits.resize(VOCAB_SIZE);
        for (int g = 0; g < max_tokens; ++g) {
            std::printf("[Gen %d] tok=%d text='%s'\n", g, next_tok, tok.decode({next_tok}).c_str());
            std::fflush(stdout);
            ++gen_count;
            if (next_tok == tok.eos_id) break;
            push_oneshot_recent(next_tok);
            if (g + 1 < max_tokens) {
                int pos = n_prompt + g;
                if (can_graph && !oneshot_cpu_sample) {
                    prep_embed(&next_tok, pos, 1);
                    if (!dec_exec) {
                        cuda_dyn::CUgraph g_cap = nullptr;
                        cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                        forward_gpu_device(pos, 1, true, false, false, nullptr);
                        sample_head_gpu(cu, wf, gm, st, d_finals, 1, &next_tok, false);
                        cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                        cu.check(cu.api.cuGraphInstantiateWithFlags(&dec_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                        if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                    }
                    cu.check(cu.api.cuGraphLaunch(dec_exec, cu.stream), "cuGraphLaunch");
                    cu.d2h_async(&next_tok, st.d_best, sizeof(int));
                    cu.sync();
                } else if (can_graph && oneshot_cpu_sample) {
                    prep_embed(&next_tok, pos, 1);
                    if (prep_gpu_sample(cu, st, def_sp, rng, &oneshot_recent, false)) {
                        if (!samp_exec) {
                            cuda_dyn::CUgraph g_cap = nullptr;
                            cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                            forward_gpu_device(pos, 1, true, false, false, nullptr);
                            launch_gpu_sample(cu, wf, gm, st, d_finals);
                            cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                            cu.check(cu.api.cuGraphInstantiateWithFlags(&samp_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                            if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                        }
                        cu.check(cu.api.cuGraphLaunch(samp_exec, cu.stream), "cuGraphLaunch");
                        cu.d2h_async(&next_tok, st.d_best, sizeof(int));
                        cu.sync();
                        if (next_tok < 0) {
                            compute_logits_gpu(cu, wf, gm, st, d_finals, 1);
                            cu.d2h_async(h_logits.data(), st.d_logits, static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
                            cu.sync();
                            next_tok = sample_logits_cpu(h_logits.data(), VOCAB_SIZE, def_sp, rng, &oneshot_recent);
                        }
                    } else {
                        if (!logits_exec) {
                            cuda_dyn::CUgraph g_cap = nullptr;
                            cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                            forward_gpu_device(pos, 1, true, false, false, nullptr);
                            compute_logits_gpu(cu, wf, gm, st, d_finals, 1);
                            cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                            cu.check(cu.api.cuGraphInstantiateWithFlags(&logits_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                            if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                        }
                        cu.check(cu.api.cuGraphLaunch(logits_exec, cu.stream), "cuGraphLaunch");
                        cu.d2h_async(h_logits.data(), st.d_logits, static_cast<size_t>(VOCAB_SIZE) * sizeof(float));
                        cu.sync();
                        next_tok = sample_logits_cpu(h_logits.data(), VOCAB_SIZE, def_sp, rng, &oneshot_recent);
                    }
                } else {
                    ProfAcc pa;
                    bool do_p = (profile && g == 1);
                    auto tp0 = std::chrono::steady_clock::now();
                    forward_gpu(&next_tok, pos, 1, true, false, false, do_p ? &pa : nullptr);
                    if (do_p) cu.sync();
                    auto tp1 = std::chrono::steady_clock::now();
                    sample_head_gpu(cu, wf, gm, st, d_finals, 1, &next_tok, true, &def_sp, &rng, &oneshot_recent);
                    auto tp2 = std::chrono::steady_clock::now();
                    if (do_p) {
                        std::printf("[Profile g=2] forward=%.1f ms (prep=%.1f qkv=%.1f attn=%.1f o=%.1f gate=%.1f gu=%.1f dn=%.1f rest=%.1f) | head=%.1f ms\n",
                            std::chrono::duration<double, std::milli>(tp1 - tp0).count(),
                            pa.prep, pa.qkv, pa.attn, pa.oproj, pa.gate, pa.gu, pa.dn, pa.rest,
                            std::chrono::duration<double, std::milli>(tp2 - tp1).count());
                    }
                }
            }
        }
        destroy_graphs();
        double dc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - dc0).count();
        std::printf("[Decode] gen=%d in %.2f s (%.2f tok/s)\n", gen_count, dc_s, gen_count / std::max(1e-6, dc_s));
    } else {
        int cur_tok = next_tok;
        int cur_pos = n_prompt;
        int gen_count = 0, total_drafted = 0, total_accepted = 0, rounds = 0;
        double draft_sec = 0.0;
        std::vector<int> drafted;
        std::vector<float> draft_probs;
        std::vector<std::vector<std::pair<int, float>>> draft_dists;
        std::vector<int> rec_tmp;
        const int spec_M_max = draft_k + 1;
        if (can_graph) st.init_snaps(cu, spec_M_max);
        while (gen_count < max_tokens) {
            std::printf("[Gen %d] tok=%d text='%s'\n", gen_count, cur_tok, tok.decode({cur_tok}).c_str());
            std::fflush(stdout);
            ++gen_count;
            if (cur_tok == tok.eos_id || gen_count >= max_tokens) break;
            push_oneshot_recent(cur_tok);

            int rem = max_tokens - gen_count;
            int cur_k = std::min(draft_k, rem);
            auto dt0 = std::chrono::steady_clock::now();
            drafted.clear();
            draft_probs.clear();
            draft_dists.clear();
            int dtok = cur_tok;
            rec_tmp = oneshot_recent;
            for (int s = 0; s < cur_k; ++s) {
                float dprob = 1.0f;
                std::vector<std::pair<int, float>> ddist;
                int nxt = draft_step_gpu(cu, wf, gm, st, gd, emb_norm, 0, dtok, cur_pos + s, s,
                    (draft_p_min > 0.0f || oneshot_cpu_sample) ? &dprob : nullptr,
                    oneshot_cpu_sample ? &ddist : nullptr,
                    oneshot_cpu_sample ? &def_sp : nullptr,
                    oneshot_cpu_sample ? &rng : nullptr,
                    oneshot_cpu_sample ? &rec_tmp : nullptr,
                    draft_p_min > 0.0f, can_graph);
                if (draft_p_min > 0.0f && dprob < draft_p_min) break;
                drafted.push_back(nxt);
                if (oneshot_cpu_sample) {
                    draft_probs.push_back(std::max(1e-8f, dprob));
                    draft_dists.push_back(std::move(ddist));
                    if (nxt >= 0 && nxt < 199998) rec_tmp.push_back(nxt);
                }
                dtok = nxt;
                if (nxt == tok.eos_id) break;
            }
            draft_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - dt0).count();
            int actual_k = static_cast<int>(drafted.size());
            total_drafted += actual_k;
            ++rounds;

            int M = actual_k + 1;
            std::vector<int> verify_toks(M);
            verify_toks[0] = cur_tok;
            for (int i = 0; i < actual_k; ++i) verify_toks[i + 1] = drafted[i];

            int matched = 0;
            bool stopped = false;
            int next_after = 0;

            if (!oneshot_cpu_sample) {
                std::vector<int> preds(M);
                if (can_graph) {
                    auto& g_exec = spec_execs[M];
                    prep_embed(verify_toks.data(), cur_pos, M);
                    if (!g_exec) {
                        cuda_dyn::CUgraph g_cap = nullptr;
                        cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                        forward_gpu_device(cur_pos, M, true, true, true, nullptr);
                        sample_head_gpu(cu, wf, gm, st, d_finals, M, preds.data(), false);
                        cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                        cu.check(cu.api.cuGraphInstantiateWithFlags(&g_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                        if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                    }
                    cu.check(cu.api.cuGraphLaunch(g_exec, cu.stream), "cuGraphLaunch");
                    cu.d2h_async(preds.data(), st.d_best, static_cast<size_t>(M) * sizeof(int));
                    cu.sync();
                } else {
                    st.init_snaps(cu, M);
                    forward_gpu(verify_toks.data(), cur_pos, M, true, true, true);
                    sample_head_gpu(cu, wf, gm, st, d_finals, M, preds.data());
                }
                for (int i = 0; i < actual_k; ++i) {
                    if (preds[i] == drafted[i]) {
                        ++matched;
                        ++total_accepted;
                        push_oneshot_recent(drafted[i]);
                        std::printf("[Gen %d] tok=%d text='%s' (drafted)\n", gen_count, drafted[i], tok.decode({drafted[i]}).c_str());
                        std::fflush(stdout);
                        ++gen_count;
                        if (drafted[i] == tok.eos_id || gen_count >= max_tokens) { stopped = true; break; }
                    } else {
                        break;
                    }
                }
                next_after = preds[matched];
            } else {
                std::vector<std::vector<int>> rec_vecs(M);
                std::vector<const std::vector<int>*> rec_ptrs(M);
                rec_vecs[0] = oneshot_recent;
                rec_ptrs[0] = &rec_vecs[0];
                for (int i = 0; i < actual_k; ++i) {
                    rec_vecs[i + 1] = rec_vecs[i];
                    if (drafted[i] >= 0 && drafted[i] < 199998) rec_vecs[i + 1].push_back(drafted[i]);
                    rec_ptrs[i + 1] = &rec_vecs[i + 1];
                }
                bool prep_ok = prep_gpu_sample_batch(cu, st, def_sp, rec_ptrs, M, false);
                std::vector<std::vector<std::pair<int, float>>> p_dists;
                if (prep_ok && can_graph) {
                    auto& gs_exec = spec_samp_execs[M];
                    prep_embed(verify_toks.data(), cur_pos, M);
                    if (!gs_exec) {
                        cuda_dyn::CUgraph g_cap = nullptr;
                        cu.check(cu.api.cuStreamBeginCapture(cu.stream, 0), "cuStreamBeginCapture");
                        forward_gpu_device(cur_pos, M, true, true, true, nullptr);
                        launch_gpu_sample_dist_batch(cu, wf, gm, st, d_finals, M);
                        cu.check(cu.api.cuStreamEndCapture(cu.stream, &g_cap), "cuStreamEndCapture");
                        cu.check(cu.api.cuGraphInstantiateWithFlags(&gs_exec, g_cap, 0), "cuGraphInstantiateWithFlags");
                        if (cu.api.cuGraphDestroy) cu.api.cuGraphDestroy(g_cap);
                    }
                    cu.check(cu.api.cuGraphLaunch(gs_exec, cu.stream), "cuGraphLaunch");
                    read_gpu_sparse_dists(cu, st, M, def_sp, rng, rec_ptrs, p_dists, nullptr);
                } else if (prep_ok) {
                    st.init_snaps(cu, M);
                    forward_gpu(verify_toks.data(), cur_pos, M, true, true, true);
                    launch_gpu_sample_dist_batch(cu, wf, gm, st, d_finals, M);
                    read_gpu_sparse_dists(cu, st, M, def_sp, rng, rec_ptrs, p_dists, nullptr);
                } else {
                    st.init_snaps(cu, M);
                    forward_gpu(verify_toks.data(), cur_pos, M, true, true, true);
                    compute_logits_gpu(cu, wf, gm, st, d_finals, M);
                    std::vector<float> v_logits(static_cast<size_t>(M) * VOCAB_SIZE);
                    cu.d2h_async(v_logits.data(), st.d_logits, v_logits.size() * sizeof(float));
                    cu.sync();
                    p_dists.resize(M);
                    for (int i = 0; i < M; ++i) {
                        sample_probs_cpu(v_logits.data() + static_cast<size_t>(i) * VOCAB_SIZE, VOCAB_SIZE, def_sp, rng, rec_ptrs[i], &p_dists[i], nullptr, false);
                    }
                }
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                bool rejected = false;
                for (int i = 0; i < actual_k; ++i) {
                    float p_val = prob_lookup(p_dists[i], drafted[i]);
                    float q_val = draft_probs[i];
                    if (u01(rng) <= std::min(1.0f, p_val / q_val)) {
                        ++matched;
                        ++total_accepted;
                        push_oneshot_recent(drafted[i]);
                        std::printf("[Gen %d] tok=%d text='%s' (drafted)\n", gen_count, drafted[i], tok.decode({drafted[i]}).c_str());
                        std::fflush(stdout);
                        ++gen_count;
                        if (drafted[i] == tok.eos_id || gen_count >= max_tokens) { stopped = true; break; }
                    } else {
                        next_after = sample_residual_cpu(p_dists[i], draft_dists[i], rng);
                        rejected = true;
                        break;
                    }
                }
                if (!stopped && !rejected) {
                    next_after = draw_from_sparse_dist(p_dists[matched], rng, nullptr);
                }
            }
            if (stopped) break;
            if (matched < actual_k) st.restore_snap(cu, matched);
            gd.append_ctx_batch(cu, d_taps, cur_pos, matched + 1);
            cur_pos += matched + 1;
            cur_tok = next_after;
        }
        destroy_graphs();
        double dc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - dc0).count();
        std::printf("[Spec] gen=%d rounds=%d drafted=%d accepted=%d (%.1f%%) draft_s=%.2f total_decode_s=%.2f (%.2f tok/s)\n",
            gen_count, rounds, total_drafted, total_accepted,
            total_drafted ? (100.0 * total_accepted / total_drafted) : 0.0,
            draft_sec, dc_s, gen_count / std::max(1e-6, dc_s));
    }
    return 0;
}
