# neutrino2

Standalone C++17 / CUDA inference engine for **Neutrino-2** (`FERMV51` + `FERMSPC1`) — a single portable binary with zero Python or CUDA Toolkit runtime dependencies.

> [!NOTE]
> - **Independent project:** This repository is not affiliated with, endorsed by, or officially supported by **Fermion Research**. Neutrino-2 and Fermion Research are trademarks of their respective owners.
> - **AI-assisted development:** This codebase was developed with the assistance of AI coding tools (vibe coded) and is provided as-is. Please review carefully before production use.
> - **Maintenance:** Provided as-is and not actively maintained; feel free to fork.

- **GPU by default, auto CPU fallback:** Dynamically loads `nvcuda.dll` (Windows) or `libcuda.so.1` (Linux) using embedded AOT PTX for `sm_61` (Pascal), `sm_75` (Turing), and `sm_86` (Ampere+). Falls back automatically to OpenMP + AVX2/FMA CPU kernels if no compatible CUDA GPU is present (or pass `--backend cpu` / `--cpu`).
- **No external runtime DLLs (Windows static build):** Links only `KERNEL32.dll`, `msvcrt.dll`, and `WS2_32.dll`.
- **Fits on 6–8 GB GPUs:** Runs the native ~4.8 GB `FERMV51` weights directly without re-quantizing, with `fp16`, `q8`, or `q4` (`n2kv4`) KV cache on both GPU and CPU.

## Features

- **KV Cache Quantization (`--kv-cache` / `--kv`):** `fp16` (`f16`, default), `q8` (`int8` / `balanced`), `q4` (`n2kv4` / `int4` / `compact`), or `auto` on both GPU and CPU — fits 26.4B parameters + context in ~4.8 GiB VRAM.
- **Speculative Decoding (`--draft` / `--no-spec`):** Supports `FERMSPC1` draft weights with `--draft-k` (default `4`) and `--draft-p-min` (default `0.4`), `--no-spec` to skip loading any supplied draft path, greedy & sampled verification, fused small-batch `B = 2..5` MoE / multi-vector LM head kernels, and per-step CUDA Graphs.
- **Sampling & Reasoning Controls:** `--temp` / `--temperature`, `--top-p`, `--min-p`, `--repeat-penalty`, `--repeat-last-n`, DRY penalty (`--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-last-n`), `--thinking` / `--effort` / `--reasoning-effort` (`none`..`xhigh` or `0.0..0.99`), and `--thinking-budget`.
- **CLI & Flag Aliases:** Optional `serve` / `chat` first-arg subcommands, `--backend auto|cuda|gpu|native|cpu` (with `--cpu` alias), and `--max-seq` / `--max-context` / `--ctx` accepting `k`/`K` suffixes (e.g., `16k`, `128k`).
- **Interactive CLI (`--cli` / `chat`):** Multi-turn chat with `/clear` and `/exit`.
- **OpenAI-Compatible HTTP Server (`--serve` / `serve`):**
  - Endpoints: `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`, `GET /v1/models`, `GET /health` (streaming SSE and non-streaming).
  - Tool calling (`tools`, `tool_choice`, `tool_calls`, `role: "tool"`, unique per-request `call_n2_<req>_<idx>` IDs, JSON repair, and period-`2..6` + noisy tool-loop guard).
  - Multi-client host-RAM LRU prefix KV cache (`--serve-cache-mb`, default `512`) with linear-lineage pruning, lightweight auto-freed RAM local+conv rollback checkpoint for temporary loop-nudge turns, and optional disk spill (`--prefix-cache-dir`).
  - Verbose logging: `--debug` and `--debug-log PATH` to log HTTP requests, headers, bodies, formatted prompts, raw token stream, parsed output/tool calls, and errors to stdout and disk.
- **CPU Optimizations (`--cpu`):** Runtime-dispatched AVX2+FMA kernels, `int8` codebooks, LRU hot-expert cache (`--cpu-cache-mb`, default `1024`), and cached R3 rotations.

## Measured Performance (`--kv-cache q4`)

| Hardware | Workload | Prefill | Decode | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **RTX 3060 Ti 8 GB (`sm_86`)** | 2,048 tok prompt | `1037.6 tok/s` | `48.8 tok/s` | `chunk=1024` |
| **RTX 3060 Ti 8 GB (`sm_86`)** | 16,384 tok prompt | `1002.3 tok/s` | `46.0 tok/s` | `chunk=1024` |
| **RTX 3060 Ti 8 GB (`sm_86`)** | Chat (`"hello"`, 11 tok) | `134.5 tok/s` | `49.8 tok/s` | — |
| **RTX 3060 Ti 8 GB (`sm_86`)** | Mars 64 tok greedy | `147.8 tok/s` | `46.4 tok/s` | `--draft --draft-p-min 0.6`: `46.4 tok/s` (`95.2%` acc) |
| **RTX 3060 Ti 8 GB (`sm_86`)** | Structured count 64 tok | `112.0 tok/s` | `47.7 tok/s` | `--draft --draft-p-min 0.4`: **`76.8 tok/s`** (`100%` acc, **1.61x**) |
| **Quadro P3000 6 GB (`sm_61`)** | 2,048 tok prompt | `64.0 tok/s` | `13.2 tok/s` | Fits in `~4.8 GiB` VRAM |
| **Quadro P3000 6 GB (`sm_61`)** | Chat (`"hello"`, 11 tok) | `31.8 tok/s` | `12.1 tok/s` | — |
| **Quadro P3000 6 GB (`sm_61`)** | Mars 64 tok greedy | `34.1 tok/s` | `11.2 tok/s` | `--draft --draft-p-min 0.6`: `9.2 tok/s` (`63.6%` acc) |
| **Quadro P3000 6 GB (`sm_61`)** | Structured count 64 tok | `26.2 tok/s` | `11.4 tok/s` | `--draft --draft-p-min 0.4`: **`14.9 tok/s`** (`100%` acc, **1.31x**) |
| **CPU (AVX2+FMA, 8 threads)** | Chat (`"hello"`, 11 tok) | `3.8 tok/s` | `1.3 tok/s` | `q4` KV cache |

> **Note on `--draft-p-min`:** Because Neutrino-2 uses 8-of-128 MoE routing, a batch of `M = 5` verify tokens activates roughly 22–28 unique experts vs. 8 at `B = 1`. Raising `--draft-p-min` to `0.6` avoids wasted verify passes on open-ended prose, while `0.4` works best for high-acceptance structured generation.

## Model Weights (Not Included)

Model weights are **not** included in this repository. Download them directly from Hugging Face:

- **[FermionResearch/Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)**
  - `neutrino-2-server.weights` (required, ~4.8 GB)
  - `tokenizer.json` (required)
  - `neutrino-2-draft-server.weights` (optional, for `--draft` speculative decoding)

Place them in a `weights/` directory (ignored by git). The weights are governed by the **Fermion Community License 1.1** (separate from this repository's MIT license).

## Prebuilt Releases

Tagged releases (`v*`) are built reproducibly on GitHub Actions via [`.github/workflows/release.yml`](.github/workflows/release.yml), publishing `neutrino2-win64.exe` (static, zero external runtime DLLs), `neutrino2-linux-x86_64`, `SHA256SUMS.txt`, and SLSA build provenance attestations. Verify any downloaded binary with:

```bash
gh attestation verify neutrino2-win64.exe --repo ghbench/neutrino2
gh attestation verify neutrino2-linux-x86_64 --repo ghbench/neutrino2
```

## Building From Source

`neutrino2_ptx.h` is pre-generated, so **no CUDA Toolkit is required** to compile the engine.

### Linux (CMake)

Dependencies: C++17 compiler, CMake >= 3.16, `zlib`, `nlohmann-json`, OpenMP.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Windows Static Cross-Compile (MinGW-w64)

Produces a standalone `neutrino2.exe` with no external runtime DLLs (requires static `zlib` and `nlohmann/json.hpp` in include path):

```bash
x86_64-w64-mingw32-g++ -O3 -std=c++17 -static -fopenmp -I. \
  neutrino2.cpp fermion_v51.cpp -o neutrino2.exe -lz -lpthread -lws2_32
x86_64-w64-mingw32-strip neutrino2.exe
```

### Optional: Regenerating Embedded PTX

If you modify `neutrino2_cuda_kernels.cuh`, regenerate `neutrino2_ptx.h` with Python and the CUDA Toolkit (`nvrtc`):

```bash
python gen_ptx.py
```

`gen_ptx.py` reads `CUDA_PATH` (Windows) or `CUDA_HOME` / `/usr/local/cuda` (Linux) and compiles PTX for `compute_61`, `compute_75`, and `compute_86`.

## Usage

### Interactive CLI

```bash
./neutrino2 --cli \
  --model weights/neutrino-2-server.weights \
  --tokenizer weights/tokenizer.json \
  --draft weights/neutrino-2-draft-server.weights \
  --kv-cache q4 \
  --temp 0.7 \
  --thinking 0.7
```

### OpenAI-Compatible Server

```bash
./neutrino2 --serve --host 127.0.0.1 --port 8080 \
  --model weights/neutrino-2-server.weights \
  --tokenizer weights/tokenizer.json \
  --kv-cache q4 \
  --max-seq 16384 \
  --serve-cache-mb 512
```

### One-Shot Prompt

```bash
./neutrino2 \
  --model weights/neutrino-2-server.weights \
  --tokenizer weights/tokenizer.json \
  --kv-cache q4 \
  --max-tokens 128 \
  --prompt "Write a short paragraph about Mars."
```

Force CPU mode with `--backend cpu` (or `--cpu`), optionally with `--threads N --cpu-cache-mb 1024`. Run `./neutrino2 --help` for all flags.

## Third-Party Libraries & License

- This repository's source code is licensed under the **[MIT License](LICENSE)**.
- Uses **[nlohmann/json](https://github.com/nlohmann/json)** (MIT License) and **[zlib](https://zlib.net/)** (zlib License) at build time.
- Model weights are distributed separately by Fermion Research under their own license terms.
