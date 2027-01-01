#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace n2_cli {

constexpr int DRAFT_MAX_STEPS = 8;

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

inline std::string to_lower_str(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

inline float parse_thinking_effort(const std::string& raw) {
    std::string s = to_lower_str(raw);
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

inline int parse_ctx_len(const std::string& raw) {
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

inline std::string format_effort_str(float e) {
    if (e <= 0.0f) return "0";
    e = std::min(0.99f, e);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", e);
    std::string s(buf);
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s.empty() ? "0" : s;
}

struct CliConfig {
    std::string wpath;
    std::string tpath;
    std::string dpath;
    std::string prompt_file;
    std::string host = "127.0.0.1";
    std::string prompt;
    std::string prefix_cache_dir;
    std::string debug_log_path;
    bool show_help = false;
    bool has_prompt = false;
    bool raw_mode = false;
    bool profile = false;
    bool cli_mode = false;
    bool serve_mode = false;
    bool max_seq_set = false;
    bool force_cpu = false;
    bool force_gpu = false;
    bool no_spec = false;
    bool kv_auto = false;
    bool tokenize_only = false;
    bool prefill_chunk_set = false;
    bool debug_log = false;
    int num_threads = 0;
    int cpu_cache_mb = 1024;
    int max_tokens = -1;
    int draft_k = 4;
    float draft_p_min = 0.4f;
    int prefill_chunk = 256;
    int max_seq = 512;
    int port = 8080;
    int serve_cache_mb = 512;
    int thinking_budget_arg = -1; // -1 = auto, 0 = unlimited
    int kv_mode = 0;              // 0=fp16, 1=q4, 2=q8
    float thinking_effort = 0.0f;
    SampleParams def_sp;
};

inline std::string format_cli_help(const char* argv0) {
    const std::string prog = (argv0 && argv0[0]) ? argv0 : "neutrino2";
    return
        "Usage:\n"
        "  " + prog + "                              Start interactive CLI (GPU default, auto CPU fallback)\n"
        "  " + prog + " --cli | chat                 Interactive multi-turn CLI chat\n"
        "  " + prog + " --serve | serve [--host H] [--port P]  OpenAI-compatible HTTP server\n"
        "  " + prog + " <weights> <tokenizer> [prompt] [max_tokens] [draft.weights] [options]\n\n"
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
        "  --debug-log PATH        Write debug logs to file (implies --debug)\n";
}

inline bool parse_cli_args(
    int argc,
    char** argv,
    CliConfig& cfg,
    std::string& err,
    const std::function<bool(const std::string&)>& exists_fn = {}) {
    cfg = CliConfig{};
    err.clear();

    auto need_val = [&](int& a, const std::string& arg, const char*& out) -> bool {
        if (a + 1 >= argc) {
            err = "Missing value for option '" + arg + "'.";
            return false;
        }
        out = argv[++a];
        return true;
    };

    bool opts_done = false;
    std::vector<std::string> pos_args;
    for (int a = 1; a < argc; ++a) {
        std::string arg = argv[a];
        if (!opts_done && a == 1 && arg == "serve") { cfg.serve_mode = true; continue; }
        if (!opts_done && a == 1 && arg == "chat") { cfg.cli_mode = true; continue; }
        if (!opts_done && arg == "--") { opts_done = true; continue; }
        if (!opts_done && (arg == "-h" || arg == "--help")) {
            cfg.show_help = true;
            return true;
        }
        if (!opts_done) {
            const char* val = nullptr;
            if (arg == "--backend") {
                if (!need_val(a, arg, val)) return false;
                std::string bk = to_lower_str(val);
                if (bk == "cpu") { cfg.force_cpu = true; cfg.force_gpu = false; }
                else if (bk == "cuda" || bk == "gpu" || bk == "native") { cfg.force_cpu = false; cfg.force_gpu = true; }
                else if (bk == "auto") { cfg.force_cpu = false; cfg.force_gpu = false; }
                else {
                    err = "Unknown --backend '" + bk + "'. Expected: auto, cuda, gpu, native, or cpu.";
                    return false;
                }
            }
            else if (arg == "--cpu") { cfg.force_cpu = true; cfg.force_gpu = false; }
            else if (arg == "--no-spec") cfg.no_spec = true;
            else if (arg == "--cpu-cache-mb") {
                if (!need_val(a, arg, val)) return false;
                cfg.cpu_cache_mb = std::max(0, std::atoi(val));
            }
            else if (arg == "--threads") {
                if (!need_val(a, arg, val)) return false;
                cfg.num_threads = std::max(1, std::atoi(val));
            }
            else if (arg == "--tokenize-only") cfg.tokenize_only = true;
            else if (arg == "--cli") cfg.cli_mode = true;
            else if (arg == "--serve") cfg.serve_mode = true;
            else if (arg == "--raw") cfg.raw_mode = true;
            else if (arg == "--profile") cfg.profile = true;
            else if (arg == "--model") {
                if (!need_val(a, arg, val)) return false;
                cfg.wpath = val;
            }
            else if (arg == "--tokenizer") {
                if (!need_val(a, arg, val)) return false;
                cfg.tpath = val;
            }
            else if (arg == "--draft") {
                if (!need_val(a, arg, val)) return false;
                cfg.dpath = val;
            }
            else if (arg == "--host") {
                if (!need_val(a, arg, val)) return false;
                cfg.host = val;
            }
            else if (arg == "--port") {
                if (!need_val(a, arg, val)) return false;
                cfg.port = std::atoi(val);
            }
            else if (arg == "--serve-cache-mb") {
                if (!need_val(a, arg, val)) return false;
                cfg.serve_cache_mb = std::max(0, std::atoi(val));
            }
            else if (arg == "--prefix-cache-dir") {
                if (!need_val(a, arg, val)) return false;
                cfg.prefix_cache_dir = val;
            }
            else if (arg == "--debug") cfg.debug_log = true;
            else if (arg == "--debug-log") {
                if (!need_val(a, arg, val)) return false;
                cfg.debug_log_path = val;
                cfg.debug_log = true;
            }
            else if (arg == "--temp" || arg == "--temperature") {
                if (!need_val(a, arg, val)) return false;
                cfg.def_sp.temp = std::max(0.0f, static_cast<float>(std::atof(val)));
            }
            else if (arg == "--top-p") {
                if (!need_val(a, arg, val)) return false;
                cfg.def_sp.top_p = std::max(0.01f, std::min(1.0f, static_cast<float>(std::atof(val))));
            }
            else if (arg == "--min-p") {
                if (!need_val(a, arg, val)) return false;
                cfg.def_sp.min_p = std::max(0.0f, std::min(1.0f, static_cast<float>(std::atof(val))));
            }
            else if (arg == "--repeat-penalty") {
                if (!need_val(a, arg, val)) return false;
                cfg.def_sp.repeat_penalty = std::max(0.1f, static_cast<float>(std::atof(val)));
            }
            else if (arg == "--repeat-last-n") {
                if (!need_val(a, arg, val)) return false;
                cfg.def_sp.repeat_last_n = std::max(0, std::atoi(val));
            }
            else if (arg == "--dry-multiplier") {
                if (!need_val(a, arg, val)) return false;
                cfg.def_sp.dry_multiplier = std::max(0.0f, static_cast<float>(std::atof(val)));
            }
            else if (arg == "--dry-base") {
                if (!need_val(a, arg, val)) return false;
                cfg.def_sp.dry_base = std::max(1.0f, static_cast<float>(std::atof(val)));
            }
            else if (arg == "--dry-allowed-length") {
                if (!need_val(a, arg, val)) return false;
                cfg.def_sp.dry_allowed_length = std::max(1, std::atoi(val));
            }
            else if (arg == "--dry-last-n") {
                if (!need_val(a, arg, val)) return false;
                cfg.def_sp.dry_penalty_last_n = std::max(0, std::atoi(val));
            }
            else if (arg == "--thinking" || arg == "--effort" || arg == "--reasoning-effort") {
                if (!need_val(a, arg, val)) return false;
                cfg.thinking_effort = parse_thinking_effort(val);
            }
            else if (arg == "--thinking-budget") {
                if (!need_val(a, arg, val)) return false;
                cfg.thinking_budget_arg = std::max(0, std::atoi(val));
            }
            else if (arg == "--kv-cache" || arg == "--kv") {
                if (!need_val(a, arg, val)) return false;
                std::string kv = to_lower_str(val);
                if (kv == "auto") { cfg.kv_auto = true; }
                else if (kv == "q4" || kv == "n2kv4" || kv == "int4" || kv == "compact") { cfg.kv_mode = 1; cfg.kv_auto = false; }
                else if (kv == "q8" || kv == "int8" || kv == "balanced") { cfg.kv_mode = 2; cfg.kv_auto = false; }
                else if (kv == "fp16" || kv == "f16") { cfg.kv_mode = 0; cfg.kv_auto = false; }
                else {
                    err = "Unknown --kv-cache '" + kv + "'. Expected: fp16, f16, q8, int8, balanced, q4, n2kv4, int4, compact, or auto.";
                    return false;
                }
            }
            else if (arg == "--prompt") {
                if (!need_val(a, arg, val)) return false;
                cfg.prompt = val;
                cfg.has_prompt = true;
            }
            else if (arg == "--max-tokens") {
                if (!need_val(a, arg, val)) return false;
                cfg.max_tokens = std::atoi(val);
            }
            else if (arg == "--draft-k") {
                if (!need_val(a, arg, val)) return false;
                cfg.draft_k = std::max(1, std::min(DRAFT_MAX_STEPS, std::atoi(val)));
            }
            else if (arg == "--draft-p-min") {
                if (!need_val(a, arg, val)) return false;
                cfg.draft_p_min = std::max(0.0f, std::min(1.0f, static_cast<float>(std::atof(val))));
            }
            else if (arg == "--prefill-chunk") {
                if (!need_val(a, arg, val)) return false;
                cfg.prefill_chunk = std::max(1, std::min(1024, std::atoi(val)));
                cfg.prefill_chunk_set = true;
            }
            else if (arg == "--max-seq" || arg == "--max-context" || arg == "--ctx") {
                if (!need_val(a, arg, val)) return false;
                cfg.max_seq = parse_ctx_len(val);
                cfg.max_seq_set = true;
            }
            else if (arg == "--prompt-file") {
                if (!need_val(a, arg, val)) return false;
                cfg.prompt_file = val;
                cfg.has_prompt = true;
            }
            else if (arg.size() >= 2 && arg[0] == '-') {
                err = "Unknown option '" + arg + "'. Run with --help for usage.";
                return false;
            }
            else {
                pos_args.push_back(arg);
            }
        } else {
            pos_args.push_back(arg);
        }
    }

    size_t pi = 0;
    if (cfg.wpath.empty() && pi < pos_args.size() && exists_fn && exists_fn(pos_args[pi])) {
        cfg.wpath = pos_args[pi++];
        if (cfg.tpath.empty() && pi < pos_args.size() && exists_fn(pos_args[pi])) {
            cfg.tpath = pos_args[pi++];
        }
    }
    if (!cfg.has_prompt && pi < pos_args.size()) { cfg.prompt = pos_args[pi++]; cfg.has_prompt = true; }
    if (cfg.max_tokens < 0 && pi < pos_args.size()) cfg.max_tokens = std::atoi(pos_args[pi++].c_str());
    if (cfg.dpath.empty() && pi < pos_args.size()) cfg.dpath = pos_args[pi++];
    if (cfg.no_spec) cfg.dpath.clear();

    if (!cfg.cli_mode && !cfg.serve_mode && !cfg.has_prompt && !cfg.tokenize_only) cfg.cli_mode = true;
    if (cfg.max_tokens < 0) cfg.max_tokens = (cfg.cli_mode || cfg.serve_mode) ? 512 : 128;
    if (!cfg.max_seq_set && (cfg.cli_mode || cfg.serve_mode)) cfg.max_seq = 2048;

    return true;
}

} // namespace n2_cli
