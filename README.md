<div align="center">

# 🔥 Hearth

**Pure-Rust LLM inference for ternary models — from GGUF file to generated token, zero C dependencies.**

[![CI](https://github.com/Eric-Lautanen/hearth/actions/workflows/ci.yml/badge.svg)](https://github.com/Eric-Lautanen/hearth/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE-MIT)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE-APACHE)
[![Platform](https://img.shields.io/badge/platform-Windows_%7C_Linux_%7C_macOS-lightgrey.svg)](#quick-start)
[![Rust](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](https://rustup.rs)

*Local quantized models on CPU with hand-tuned SIMD kernels. One `cargo build` away.*

</div>

```
$ hearth-chat-cli model.gguf --temp 0 --max-tokens 100 --prompt "Explain quaternions"

Quaternions are a number system that extends complex numbers. A quaternion
has one real part and three imaginary parts: q = a + bi + cj + dk where
i² = j² = k² = ijk = -1. They're used extensively in 3D computer graphics
for rotation representation, avoiding gimbal lock...
```

## What it runs

**Hearth is built for ternary models.** The hand-tuned kernels are for the Ternary Bonsai
line and its 1-bit / ternary siblings:

- **Dense Bonsai** 1.7B / 4B / 8B in `Q1_0` (1-bit) and `Q2_0` (ternary 2-bit).
- **Ternary Bonsai 2** 2B / 4B / 9B / 27B and **Ternary Bonsai 2.5** 27B — the hybrid
  `qwen35` architecture (gated-delta-net recurrent layers, full attention every 4th layer),
  in `PTQ1_0`, `PQ2_0` and (2.5) `Q2_0_G64`.
- **Loyal 6GB** (`LoyalAI/loyal-6gb`) — a 27B `qwen35` in `TQ1_0` ternary blocks with a
  Hadamard-rotated weight basis (`explicit-post` signs) and a `Q3_K` output head.

**Other formats are already coded in**, so standard GGUF packs run on the same engine
without a converter:

- **Quant formats:** `Q4_0`/`Q4_1`, `Q5_0`/`Q5_1`, `Q8_0`, `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`,
  `F16`/`BF16`/`F32`.
- **Architectures:** the dense Llama-family layout (Llama, Mistral/Mixtral, Gemma/Gemma 2,
  Qwen2/Qwen3, Phi-3 and similar tensor naming) plus the hybrid `qwen35`.

Those formats use the portable kernels; the SIMD work has gone into the ternary ones.

## Screenshots

![Hearth web chat](docs/screenshots/hearth-chat.png)

![Model downloader with per-model progress](docs/screenshots/hearth-downloads.png)

## Performance

18 packs on AMD Ryzen 7 8840HS (Zen 4, 8C/16T, DDR5), at `--temp 0 --max-tokens 50
--prompt "Hello" --prompt-raw`, idle machine, one model at a time, a warm-up run then two
measured runs each — the mean is shown (17 measured 2026-11-26, Loyal 6GB 2026-12-16).
Every model runs at its shipped worker count (dense models one worker per physical core,
the `qwen35` hybrids by their own rule). Single runs on this box vary ±5-10%, and the widest
cell in the sweep was 18% (the 2B `PTQ1_0` read 27.8 and 22.8 in the same session). Later
sessions have read the same unchanged paths 6-18% under these cells, so treat every absolute
number as a snapshot of the session that measured it: only alternating same-session pairs
carry information, and `HEARTH_QUANT_SCALAR=1` lets a before/after pair run from one binary.
The spread is what `scripts/count-sweep.py` measures for you.

| Size | Format                    | d_model | Layers | tok/s   |
| ---- | ------------------------- | ------- | ------ | ------- |
| 1.7B | Q1_0 (1-bit, 128-el)      | 2048    | 28     | **48.1** |
| 1.7B | Q2_0 (2-bit ternary)      | 2048    | 28     | **27.1** |
| 4B   | Q1_0 (1-bit, 128-el)      | 2560    | 36     | **24.4** |
| 4B   | Q2_0 (2-bit ternary)      | 2560    | 36     | **11.7** |
| 8B   | Q1_0 (1-bit, 128-el)      | 4096    | 36     | **12.4** |
| 8B   | Q2_0 (2-bit ternary)      | 4096    | 36     | **6.2** |
| 2B²  | PTQ1_0 (1-bit)            | —       | —      | **25.3** |
| 2B²  | PQ2_0 (2-bit)             | —       | —      | **25.1** |
| 4B²  | PTQ1_0 (1-bit)            | —       | —      | **12.0** |
| 4B²  | PQ2_0 (2-bit)             | —       | —      | **11.2** |
| 9B²  | PTQ1_0 (1-bit)            | —       | —      | **6.7** |
| 9B²  | PQ2_0 (2-bit)             | —       | —      | **6.3** |
| 27B² | PTQ1_0 (1-bit)            | —       | 64     | **2.2** |
| 27B² | PQ2_0 (2-bit)             | —       | 64     | **2.0** |
| 27B³ | PTQ1_0 (1-bit)            | —       | 64     | **2.2** |
| 27B³ | PQ2_0 (2-bit)             | —       | 64     | **1.9** |
| 27B³ | Q2_0 (2-bit, 64-el)       | —       | 64     | **2.0** |
| 27B⁴ | TQ1_0 (ternary, 256-el)   | 5120    | 64     | **2.6** |

² = Ternary Bonsai 2 (`qwen35` hybrid). ³ = Ternary Bonsai 2.5, the agentic refresh of the
same architecture: `PTQ1_0` matches the 2-series 27B to the rounding and `PQ2_0` is 2% under
it. The 2.5 `Q2_0` pack is stock llama.cpp's `Q2_0` — 64 weights per 18-byte group, not the
Prism fork's 128 per 34 — and runs its own kernel (`Q2_0_G64`), landing with `PQ2_0` at 2.0.
⁴ = Loyal 6GB (`qwen35`, 64 trunk layers + 1 MTP block, not run): ~380 ms/token decode (2.6
tok/s), warm quad-token prefill ~248 ms/token, on an idle box (2026-12-16). On a 16 GB machine the 27B packs' weights do not stay
resident, so the first run after a cold read is much slower (1.1-1.5); the table quotes warm
runs. The 27B runs at ~2 tok/s, so raise `--max-tokens` deliberately — the UI streams
progress and reasoning live instead of buffering a reply. Raw data:
[`docs/BUG_TRACKER.md`](docs/BUG_TRACKER.md).

## Features

- **Pure Rust, no C** — GGUF parser, BPE tokenizer, Jinja chat templates, sampler, quant kernels, KV cache, thread pool. No CMake, no `libllama`.
- **Hand-tuned ternary kernels** — Q1_0/Q1_0_G128, Q2_0, Q2_0_G64, PTQ1_0, PQ2_0 and TQ1_0 dot products (AVX2 LUT + FMA, AVX-512 VNNI where it wins, paired- and quad-token prefill kernels), Q8_0 dots, SSE4.1 + scalar fallbacks.
- **Custom thread pool** — zero syscalls per dispatch, static L2-tiled partitioning, 5.93× scaling on 8 cores.
- **Model-driven defaults** — each GGUF's `general.sampling.*` and `context_length` are honored; flags override per field.
- **Web chat UI** — model dropdown, settings seeded from the model, live tok/s, collapsible `<think>` reasoning, **model downloader** (per-model progress, queued 1-by-1, resume), and closing the last tab shuts the server down.
- **TLS track** — `hearth-tls` is pure-std, zero-dependency crypto (SHA-256 → AES-GCM → X25519 → record layer) for a future hand-rolled download transport.

## Quantization formats

| Format                            | Bits/elem | Block | Kernel                        |
| --------------------------------- | --------- | ----- | ----------------------------- |
| Q1_0 / Q1_0_G128                  | 1         | 128   | AVX2 LUT + FMA, AVX-512 VNNI  |
| Q2_0 (Prism)                      | 2         | 128   | AVX2 LUT, AVX-512 VNNI        |
| Q2_0_G64 (stock llama.cpp)        | 2         | 64    | AVX2 LUT                      |
| PTQ1_0                            | 1         | 128   | AVX2 / AVX-512, paired prefill |
| PQ2_0                             | 2         | 128   | shares Q2_0 kernels           |
| TQ1_0                             | 1.7       | 256   | AVX2 + F16C, paired prefill   |
| Q4_0 · Q4_1                       | 4         | 32    | Portable                      |
| Q5_0 · Q5_1                       | 5         | 32    | Portable                      |
| Q2_K · Q3_K · Q4_K · Q5_K · Q6_K  | 2–6       | 256   | QK block dequant              |
| Q8_0                              | 8         | 32    | Portable + fusion             |
| F16 / BF16 / F32                  | —         | —     | sgemm / f32                   |

## Install

Prebuilt releases are on the [releases page](https://github.com/Eric-Lautanen/hearth/releases),
with `SHA256SUMS` beside them. One file per platform:

| Platform | File | Notes |
| --- | --- | --- |
| Windows | `hearth-vX.Y.Z-windows-x86_64.msi` | Per-user, no admin prompt: installs to `%LOCALAPPDATA%\Programs\Hearth`, adds a Start-menu folder, an optional Desktop shortcut, an Add/Remove Programs entry, and can launch the app when setup finishes. |
| Windows | `hearth-vX.Y.Z-windows-x86_64.zip` | Portable: unzip anywhere and double-click `hearth-ui.exe`. |
| Linux | `hearth-vX.Y.Z-linux-x86_64.tar.gz` | Also `-linux-aarch64` for ARM64. Extract and run `./hearth-ui`; the archive also carries `hearth.desktop` and `hearth.svg` if you want a menu entry. |
| macOS | `hearth-vX.Y.Z-macos-arm64.zip` | Also `-macos-x86_64` for Intel. Contains `Hearth.app` — unsigned, so a first launch needs right-click → **Open**. |

Uninstalling deliberately leaves `models\` alone, because it is the one directory
meant to grow after installation: the app downloads its own models (download icon,
top-right), so nothing has to be fetched by hand. Installing puts down two files,
`hearth-ui` and `hearth-chat-cli`, and they must sit together. No console window
appears on Windows — `hearth-ui` is a GUI-subsystem binary and gives the helper
processes it spawns no window either.

## Quick start

**Prerequisites:** [Rust](https://rustup.rs) 1.88+ · an x86_64 CPU with AVX2 + FMA +
F16C (the x86-64-v3 baseline this ships: Intel Haswell 2013+, AMD Zen 2017+). The
SSE4.1/scalar fallbacks and the AVX-512 VNNI kernels are chosen by a runtime probe, so
building with `RUSTFLAGS="-C target-cpu=x86-64"` runs on older parts
· a supported GGUF in the project `models/` folder — easiest via the web UI's
download button (top-right), or manually from HuggingFace (`<repo>/resolve/main/<file>`):

| File | Size | Repo |
| ---- | ---- | ---- |
| `Bonsai-1.7B-Q1_0.gguf` | 237 MiB | [Bonsai-1.7B-gguf](https://huggingface.co/prism-ml/Bonsai-1.7B-gguf) |
| `Ternary-Bonsai-1.7B-Q2_0.gguf` | 442 MiB | [Ternary-Bonsai-1.7B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-gguf) |
| `Bonsai-4B-Q1_0.gguf` | 546 MiB | [Bonsai-4B-gguf](https://huggingface.co/prism-ml/Bonsai-4B-gguf) |
| `Ternary-Bonsai-4B-Q2_0.gguf` | 1.0 GiB | [Ternary-Bonsai-4B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-4B-gguf) |
| `Bonsai-8B-Q1_0.gguf` | 1.1 GiB | [Bonsai-8B-gguf](https://huggingface.co/prism-ml/Bonsai-8B-gguf) |
| `Ternary-Bonsai-8B-Q2_0.gguf` | 2.0 GiB | [Ternary-Bonsai-8B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-8B-gguf) |
| `Ternary-Bonsai-2-2B-PTQ1_0.gguf` | 409 MiB | [Ternary-Bonsai-2-2B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf) |
| `Ternary-Bonsai-2-2B-PQ2_0.gguf` | 493 MiB | [Ternary-Bonsai-2-2B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf) |
| `Ternary-Bonsai-2-4B-PTQ1_0.gguf` | 906 MiB | [Ternary-Bonsai-2-4B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) |
| `Ternary-Bonsai-2-4B-PQ2_0.gguf` | 1.1 GiB | [Ternary-Bonsai-2-4B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) |
| `Ternary-Bonsai-2-9B-PTQ1_0.gguf` | 1.9 GiB | [Ternary-Bonsai-2-9B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) |
| `Ternary-Bonsai-2-9B-PQ2_0.gguf` | 2.3 GiB | [Ternary-Bonsai-2-9B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) |
| `Ternary-Bonsai-2-27B-PTQ1_0.gguf` | 5.5 GiB | [Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) |
| `Ternary-Bonsai-2-27B-PQ2_0.gguf` | 6.7 GiB | [Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) |
| `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` | 5.6 GiB | [Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) |
| `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` | 6.8 GiB | [Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) |
| `Ternary-Bonsai-2.5-27B-Q2_0.gguf` | 7.1 GiB | [Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) |
| `loyal-6gb.gguf` | 5.7 GiB | [loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb) (manual download) |

**Build** (first build takes 2–5 min; `lto=fat`, x86_64 baseline `x86-64-v3`;
add `RUSTFLAGS="-C target-cpu=native"` for a max-perf local-only binary):

```bash
git clone https://github.com/Eric-Lautanen/hearth.git
cd hearth
cargo build --release
```

**Run** — one-shot, interactive, or web UI:

```bash
./target/release/hearth-chat-cli models/Bonsai-1.7B-Q1_0.gguf --temp 0 --max-tokens 20 --prompt "Hello" --prompt-raw
./target/release/hearth-chat-cli models/Ternary-Bonsai-1.7B-Q2_0.gguf --max-tokens 256
./target/release/hearth-chat-cli models/loyal-6gb.gguf --max-tokens 128 --prompt "What is 2+2?"
cargo build --release -p hearth-ui && ./target/release/hearth-ui   # http://127.0.0.1:8899
```

(`hearth-ui` opens the browser automatically; `--no-browser` and `--port N` available.
Closing the last tab shuts the server down ~25 s later. Interactive commands:
`/quit`, `/clear`, `/system <message>`, `/config`.)

**Downloader** (download icon, top-right): tick models, **Download selected** —
one file at a time, rest queue, each with its own bar, partials resume,
finished files appear in the dropdown. Custom `.gguf` URL row included.
Power options: `models/catalog.json` or `HEARTH_MODEL_CATALOG_JSON` overrides
the catalog; `HEARTH_DL_ALLOW_HTTP=1` permits plain-http mirrors.

**Security model:** the server binds `127.0.0.1` only — nothing off the
machine can reach it. On top of that it enforces same-machine `Host`
(kills DNS rebinding), rejects foreign `Origin` on state-changing calls
(plain `curl` has no `Origin` and is unaffected), and supports an opt-in
token for shared boxes: set `HEARTH_UI_TOKEN`, and every `/api/*` call must
carry it as `X-Hearth-Token` (or `?token=` for the event stream) — the UI
prompts once and remembers it.

### Flags & environment

Only set what you want to change — the rest follows the model:

| Flag | Default | What it does |
| ---- | ------- | ------------ |
| `<model.gguf>` | required | Model path first, no `--` prefix |
| `--temp` / `--top-k` / `--top-p` / `--min-p` | model's, else 0.7 / 40 / 0.9 / 0.0 | Sampling controls (`0` temp = deterministic) |
| `--typical-p` / `--repeat-pen` / `--seed` | 0.0 / 1.1 / random | Typical sampling, repetition penalty, fixed RNG |
| `--max-tokens` / `--max-context` | 512 / model's length | Reply budget, context window |
| `--prompt` / `--prompt-raw` | — | One-shot mode / skip the chat template |
| `--show-think` | off | Show `<think>` reasoning instead of hiding it |
| `--gpu` / `--gpu-layers N` | cpu | Put all / the first N layers on GPU; falls back to CPU when no GPU backend is present |
| `--pin-weights` | off | Mmap vs RAM (leave off for 27B-scale on 16 GB — pinning 5.9 GB died silently) |
| `--service` / `--dump-info` / `--kv-f32` | — | UI backend mode / print metadata / compat flag |

| Variable | Default | What it does |
| -------- | ------- | ------------ |
| `HEARTH_MODELS_DIR` | repo `models/` | Model folder for UI + CLI resolution |
| `HEARTH_CTX_CAP` | model's length | KV cache ceiling |
| `HEARTH_THREADS` | per path: dense = physical cores, hybrid `Q2_0`/`PQ2_0` = physical + ¼, hybrid `PTQ1_0` = ¾ of logical | Worker count; overrides both paths |
| `HEARTH_PIN_WEIGHTS` | off | Same as `--pin-weights` |
| `HEARTH_MODEL_CATALOG_JSON` / `HEARTH_DL_ALLOW_HTTP` / `HEARTH_NO_AUTO_SHUTDOWN` | built-in / off / off | Catalog override, http mirrors, keep UI up |
| `HEARTH_UI_TOKEN` | off (open) | Require a token on every `/api/*` call (header or `?token=`); the UI prompts once |
| `HEARTH_QUANT_SCALAR` | off | Set to anything but `0` to force scalar quantization/Hadamard paths; used to A/B one binary against its byte-identical scalar reference |

## Architecture

```
hearth-chat-cli ─ hearth-llm (inference engine, forward pass, thread pool)
                   ├─ hearth-core · hearth-gguf · hearth-quant
                   ├─ hearth-tokenizer · hearth-sampler · hearth-compute (GPU stubs)
hearth-ui (web chat + downloader, drives hearth-chat-cli --service)
hearth-tls (hand-rolled TLS track) · hearth-diffusion (experimental images)
```

Each crate builds standalone (`hearth-gguf`, `hearth-quant`, `hearth-tokenizer`
are reusable on their own). The pool dispatches matmuls with zero syscalls and
static L2-tiled partitioning (5.93× on 8 cores); the Q1_0 kernel expands 1-bit
signs through a 2 KB LUT into AVX2 FMA accumulation with a single horizontal
sum per row. Details: [`docs/`](docs/).

## License

MIT or Apache-2.0, at your option — see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
