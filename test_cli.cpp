#include "neutrino2_cli.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_pass = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

void check_near(float a, float b, const char* msg) {
    if (std::fabs(a - b) > 1e-5f) {
        std::fprintf(stderr, "FAIL: %s (got %.6f, expected %.6f)\n", msg, a, b);
        std::exit(1);
    }
    ++g_pass;
}

bool run_parse(
    const std::vector<std::string>& args,
    n2_cli::CliConfig& cfg,
    std::string& err,
    const std::vector<std::string>& fake_files = {}) {
    std::vector<std::string> storage;
    storage.reserve(args.size() + 1);
    storage.push_back("neutrino2");
    for (const auto& a : args) storage.push_back(a);

    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (auto& s : storage) argv.push_back(&s[0]);

    auto exists_fn = [&](const std::string& p) {
        return std::find(fake_files.begin(), fake_files.end(), p) != fake_files.end();
    };
    return n2_cli::parse_cli_args(static_cast<int>(argv.size()), argv.data(), cfg, err, exists_fn);
}

void check_contains(const std::string& hay, const std::string& needle, const char* msg) {
    if (hay.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL: %s (missing '%s' in '%s')\n", msg, needle.c_str(), hay.c_str());
        std::exit(1);
    }
    ++g_pass;
}

} // namespace

int main() {
    n2_cli::CliConfig cfg;
    std::string err;

    // 1. Defaults
    check(run_parse({}, cfg, err), "default parse succeeds");
    check(cfg.cli_mode && !cfg.serve_mode && !cfg.has_prompt, "default mode is cli");
    check(cfg.max_tokens == 512, "default cli max_tokens is 512");
    check(cfg.max_seq == 2048, "default cli max_seq is 2048");
    check(cfg.kv_mode == 0 && !cfg.kv_auto, "default kv is fp16");
    check(!cfg.force_cpu && !cfg.force_gpu, "default backend is auto");
    check(cfg.host == "127.0.0.1" && cfg.port == 8080, "default host/port");
    check(cfg.serve_cache_mb == 512, "default serve_cache_mb is 512");
    check(cfg.draft_k == 4, "default draft_k is 4");
    check_near(cfg.draft_p_min, 0.4f, "default draft_p_min is 0.4");
    check(cfg.cpu_cache_mb == 1024, "default cpu_cache_mb is 1024");
    check(!cfg.debug_log && cfg.debug_log_path.empty(), "default debug off");
    check(!cfg.raw_mode && !cfg.profile && !cfg.tokenize_only && !cfg.no_spec, "default bool flags false");
    check(cfg.thinking_budget_arg == -1, "default thinking_budget_arg is -1");
    check_near(cfg.thinking_effort, 0.0f, "default thinking_effort is 0");
    check(!cfg.def_sp.needs_sampling(), "default SampleParams greedy");

    // 2. Help
    check(run_parse({"-h"}, cfg, err) && cfg.show_help, "-h sets show_help");
    check(run_parse({"--help"}, cfg, err) && cfg.show_help, "--help sets show_help");

    // 3. Modes & subcommands
    check(run_parse({"serve"}, cfg, err) && cfg.serve_mode && !cfg.cli_mode, "serve subcommand");
    check(cfg.max_tokens == 512 && cfg.max_seq == 2048, "serve defaults");
    check(run_parse({"--serve"}, cfg, err) && cfg.serve_mode, "--serve flag");
    check(run_parse({"chat"}, cfg, err) && cfg.cli_mode && !cfg.serve_mode, "chat subcommand");
    check(run_parse({"--cli"}, cfg, err) && cfg.cli_mode, "--cli flag");
    check(run_parse({"--prompt", "hi"}, cfg, err) && !cfg.cli_mode && !cfg.serve_mode && cfg.has_prompt && cfg.prompt == "hi", "--prompt one-shot");
    check(cfg.max_tokens == 128 && cfg.max_seq == 512, "one-shot defaults");
    check(run_parse({"--prompt", "- leading dash"}, cfg, err) && cfg.prompt == "- leading dash", "--prompt value starting with dash");
    check(run_parse({"--prompt-file", "p.txt"}, cfg, err) && cfg.has_prompt && cfg.prompt_file == "p.txt" && !cfg.cli_mode, "--prompt-file sets has_prompt");
    check(run_parse({"--tokenize-only"}, cfg, err) && cfg.tokenize_only && !cfg.cli_mode, "--tokenize-only does not enter cli_mode");

    // 4. Backend & --cpu
    struct BkCase { const char* val; bool cpu; bool gpu; };
    const BkCase bk_cases[] = {
        {"auto", false, false},
        {"cuda", false, true},
        {"CUDA", false, true},
        {"gpu", false, true},
        {"native", false, true},
        {"cpu", true, false},
    };
    for (const auto& c : bk_cases) {
        check(run_parse({"--backend", c.val}, cfg, err), "--backend valid");
        check(cfg.force_cpu == c.cpu && cfg.force_gpu == c.gpu, "--backend exact flags");
    }
    check(run_parse({"--cpu"}, cfg, err) && cfg.force_cpu && !cfg.force_gpu, "--cpu alias");
    check(run_parse({"--backend", "gpu", "--cpu"}, cfg, err) && cfg.force_cpu && !cfg.force_gpu, "--cpu overrides earlier --backend gpu");
    check(run_parse({"--cpu", "--backend", "cuda"}, cfg, err) && !cfg.force_cpu && cfg.force_gpu, "--backend cuda overrides earlier --cpu");

    // 5. --kv & --kv-cache
    struct KvCase { const char* val; int mode; bool is_auto; };
    const KvCase kv_cases[] = {
        {"fp16", 0, false},
        {"f16", 0, false},
        {"q8", 2, false},
        {"int8", 2, false},
        {"balanced", 2, false},
        {"q4", 1, false},
        {"n2kv4", 1, false},
        {"int4", 1, false},
        {"compact", 1, false},
        {"auto", 0, true},
    };
    for (const char* flag : {"--kv", "--kv-cache"}) {
        for (const auto& c : kv_cases) {
            check(run_parse({flag, c.val}, cfg, err), "kv flag valid");
            check(cfg.kv_auto == c.is_auto && (c.is_auto || cfg.kv_mode == c.mode), "kv exact mode");
        }
    }

    // 6. Context length & k/K suffix
    struct CtxCase { const char* flag; const char* val; int expected; };
    const CtxCase ctx_cases[] = {
        {"--max-seq", "512", 512},
        {"--max-seq", "131072", 131072},
        {"--max-context", "2k", 2048},
        {"--max-context", "16K", 16384},
        {"--ctx", "128k", 131072},
        {"--ctx", "131072", 131072},
        {"--ctx", "16", 256},
    };
    for (const auto& c : ctx_cases) {
        check(run_parse({c.flag, c.val}, cfg, err) && cfg.max_seq_set && cfg.max_seq == c.expected, "ctx exact value");
    }

    // 7. Draft & --no-spec (named + positional)
    check(run_parse({"--draft", "d.weights"}, cfg, err) && cfg.dpath == "d.weights" && !cfg.no_spec, "--draft kept");
    check(run_parse({"--draft", "d.weights", "--no-spec"}, cfg, err) && cfg.no_spec && cfg.dpath.empty(), "--draft cleared by --no-spec");
    check(run_parse({"m.weights", "t.json", "hi", "16", "d.weights"}, cfg, err, {"m.weights", "t.json"}), "positional parse");
    check(cfg.wpath == "m.weights" && cfg.tpath == "t.json" && cfg.prompt == "hi" && cfg.max_tokens == 16 && cfg.dpath == "d.weights", "positional fields exact");
    check(run_parse({"m.weights", "t.json", "hi", "16", "d.weights", "--no-spec"}, cfg, err, {"m.weights", "t.json"}), "positional + --no-spec");
    check(cfg.no_spec && cfg.dpath.empty() && cfg.wpath == "m.weights" && cfg.tpath == "t.json", "positional draft cleared by --no-spec");
    check(run_parse({"--draft-k", "3"}, cfg, err) && cfg.draft_k == 3, "--draft-k 3");
    check(run_parse({"--draft-k", "99"}, cfg, err) && cfg.draft_k == n2_cli::DRAFT_MAX_STEPS, "--draft-k clamped high");
    check(run_parse({"--draft-k", "0"}, cfg, err) && cfg.draft_k == 1, "--draft-k clamped low");
    check(run_parse({"--draft-p-min", "0.6"}, cfg, err), "--draft-p-min parse");
    check_near(cfg.draft_p_min, 0.6f, "--draft-p-min exact");
    check(run_parse({"--draft-p-min", "2.0"}, cfg, err), "--draft-p-min high clamp");
    check_near(cfg.draft_p_min, 1.0f, "--draft-p-min clamped to 1");
    check(run_parse({"--draft-p-min", "-1.0"}, cfg, err), "--draft-p-min low clamp");
    check_near(cfg.draft_p_min, 0.0f, "--draft-p-min clamped to 0");

    // 8. Sampling & penalties
    check(run_parse({"--temp", "0.6", "--top-p", "0.9", "--min-p", "0.08",
                     "--repeat-penalty", "1.1", "--repeat-last-n", "128",
                     "--dry-multiplier", "0.5", "--dry-base", "1.8",
                     "--dry-allowed-length", "3", "--dry-last-n", "512"}, cfg, err), "sampling flags parse");
    check_near(cfg.def_sp.temp, 0.6f, "temp exact");
    check_near(cfg.def_sp.top_p, 0.9f, "top-p exact");
    check_near(cfg.def_sp.min_p, 0.08f, "min-p exact");
    check_near(cfg.def_sp.repeat_penalty, 1.1f, "repeat-penalty exact");
    check(cfg.def_sp.repeat_last_n == 128, "repeat-last-n exact");
    check_near(cfg.def_sp.dry_multiplier, 0.5f, "dry-multiplier exact");
    check_near(cfg.def_sp.dry_base, 1.8f, "dry-base exact");
    check(cfg.def_sp.dry_allowed_length == 3, "dry-allowed-length exact");
    check(cfg.def_sp.dry_penalty_last_n == 512, "dry-last-n exact");
    check(cfg.def_sp.needs_sampling(), "needs_sampling true");
    check(run_parse({"--temperature", "0.75"}, cfg, err), "--temperature alias");
    check_near(cfg.def_sp.temp, 0.75f, "temperature exact");

    // 9. Thinking / reasoning effort
    struct ThinkCase { const char* val; float expected; };
    const ThinkCase think_cases[] = {
        {"none", 0.0f},
        {"minimal", 0.1f},
        {"low", 0.2f},
        {"medium", 0.45f},
        {"high", 0.8f},
        {"xhigh", 0.95f},
        {"0.7", 0.7f},
    };
    for (const char* flag : {"--thinking", "--effort", "--reasoning-effort"}) {
        for (const auto& c : think_cases) {
            check(run_parse({flag, c.val}, cfg, err), "thinking flag parse");
            check_near(cfg.thinking_effort, c.expected, "thinking exact");
        }
    }
    check(run_parse({"--thinking-budget", "4096"}, cfg, err) && cfg.thinking_budget_arg == 4096, "--thinking-budget 4096");
    check(run_parse({"--thinking-budget", "0"}, cfg, err) && cfg.thinking_budget_arg == 0, "--thinking-budget 0");

    // 10. Server, CPU, debug & misc
    check(run_parse({"--host", "0.0.0.0", "--port", "9000", "--serve-cache-mb", "4096",
                     "--prefix-cache-dir", "/tmp/pc", "--debug-log", "/tmp/dbg.log",
                     "--threads", "8", "--cpu-cache-mb", "512",
                     "--prefill-chunk", "512", "--max-tokens", "8192",
                     "--model", "mw", "--tokenizer", "tj",
                     "--raw", "--profile"}, cfg, err), "server/cpu/debug flags parse");
    check(cfg.host == "0.0.0.0" && cfg.port == 9000, "host/port exact");
    check(cfg.serve_cache_mb == 4096, "serve_cache_mb exact");
    check(cfg.prefix_cache_dir == "/tmp/pc", "prefix_cache_dir exact");
    check(cfg.debug_log && cfg.debug_log_path == "/tmp/dbg.log", "debug-log implies debug");
    check(cfg.num_threads == 8 && cfg.cpu_cache_mb == 512, "threads/cpu-cache-mb exact");
    check(cfg.prefill_chunk == 512 && cfg.prefill_chunk_set, "prefill-chunk exact");
    check(cfg.max_tokens == 8192, "max-tokens exact");
    check(cfg.wpath == "mw" && cfg.tpath == "tj", "model/tokenizer exact");
    check(cfg.raw_mode && cfg.profile, "raw/profile exact");
    check(run_parse({"--debug"}, cfg, err) && cfg.debug_log && cfg.debug_log_path.empty(), "--debug alone");

    // 11. End-of-options separator
    check(run_parse({"--", "--not-a-flag"}, cfg, err), "-- stops option parsing");
    check(cfg.has_prompt && cfg.prompt == "--not-a-flag", "-- passes arg as prompt");

    // 12. Unknown options rejected
    for (const char* bad : {"--not-a-real-flag", "--dry-run", "-z"}) {
        check(!run_parse({bad}, cfg, err), "unknown flag rejected");
        check_contains(err, "Unknown option", "unknown flag error message");
    }

    // 13. Invalid enum values rejected
    check(!run_parse({"--backend", "bogus"}, cfg, err), "invalid --backend rejected");
    check_contains(err, "Unknown --backend", "invalid --backend message");
    for (const char* flag : {"--kv", "--kv-cache"}) {
        check(!run_parse({flag, "bogus"}, cfg, err), "invalid kv rejected");
        check_contains(err, "Unknown --kv-cache", "invalid kv message");
    }

    // 14. Missing values rejected for EVERY value-taking flag
    const char* value_flags[] = {
        "--backend", "--cpu-cache-mb", "--threads",
        "--model", "--tokenizer", "--draft",
        "--host", "--port", "--serve-cache-mb", "--prefix-cache-dir", "--debug-log",
        "--temp", "--temperature", "--top-p", "--min-p",
        "--repeat-penalty", "--repeat-last-n",
        "--dry-multiplier", "--dry-base", "--dry-allowed-length", "--dry-last-n",
        "--thinking", "--effort", "--reasoning-effort", "--thinking-budget",
        "--kv-cache", "--kv",
        "--prompt", "--prompt-file", "--max-tokens",
        "--draft-k", "--draft-p-min", "--prefill-chunk",
        "--max-seq", "--max-context", "--ctx",
    };
    for (const char* flag : value_flags) {
        check(!run_parse({flag}, cfg, err), "missing value rejected");
        check_contains(err, "Missing value", "missing value message");
    }

    // 15. Documentation parity: every supported flag appears in --help output
    const std::string help = n2_cli::format_cli_help("neutrino2");
    const char* all_flags[] = {
        "--cli", "--serve", "--host", "--port",
        "--backend", "--cpu", "--cpu-cache-mb", "--threads",
        "--model", "--tokenizer", "--draft", "--no-spec",
        "--prompt", "--prompt-file", "--max-tokens",
        "--max-seq", "--max-context", "--ctx",
        "--prefill-chunk", "--draft-k", "--draft-p-min",
        "--temp", "--temperature", "--top-p", "--min-p",
        "--repeat-penalty", "--repeat-last-n",
        "--dry-multiplier", "--dry-base", "--dry-allowed-length", "--dry-last-n",
        "--thinking", "--effort", "--reasoning-effort", "--thinking-budget",
        "--kv-cache", "--kv", "--serve-cache-mb", "--prefix-cache-dir",
        "--raw", "--tokenize-only", "--profile", "--debug", "--debug-log",
    };
    for (const char* flag : all_flags) {
        check_contains(help, flag, "flag documented in --help");
    }

    std::printf("[test_cli] ALL %d assertions passed.\n", g_pass);
    return 0;
}
