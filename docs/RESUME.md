# Hearth — next session

> **Session 2026-12-02, in one paragraph.** Operator asked for `LoyalAI/loyal-6gb` to run in hearth:
> a 6.16 GB `qwen35` 27B pack (64 layers + 1 MTP block, vocab 248320, 262K ctx) whose weights are
> mostly `TQ1_0` (GGML id 34, 256-element / 54-byte ternary blocks) in a Hadamard-rotated basis
> with `prism.hadamard.sign_mode = explicit-post` (fold `W·H·D`: WHT **then** signs; the old
> `explicit` was signs then WHT), and an **unfolded** `output.weight` in `Q3_K`. Six fixes: GGUF
> block geometry for `TQ1_0`/`TQ2_0` (256 elements, 54/66 bytes — was 32/34); a new
> `hearth-quant/src/tq1_0.rs` (dequant, scalar + AVX2+F16C `q8_0` dot, paired prefill kernel, all
> bit-identity tested); rewritten `Q2_K`/`Q3_K` dequant to the reference layouts plus
> `dot_q3_k_q8_0_ptr`; `explicit-post` parsing and `hadamard_fold`/`hadamard_unfold` helpers plus a
> `had_output` flag so the head matmul does not rotate an unfolded weight; `n_layers` now subtracts
> `nextn_predict_layers` (65 → 64); and `{% generation %}` in `jinja.rs` so Loyal's template renders
> natively. Result: "What is 2+2? Answer in one sentence." → "2+2 equals 4."; ~460–475 ms/token
> decode, ~583 ms/token warm prefill paired. Detail: `docs/BUG_TRACKER.md`, newest entry first.

## Baseline to compare against (2026-12-01, this box, 50 tokens, temp 0, prompt-raw "Hello")

| model | before the sweep | after the sweep |
| --- | --- | --- |
| Bonsai-1.7B-Q1_0 | 41.29 | 47.53 |
| Ternary-Bonsai-1.7B-Q2_0 | 24.22 | 23.49 |
| Bonsai-4B-Q1_0 | 22.71 | 22.66 |
| Ternary-Bonsai-4B-Q2_0 | 10.41 | 11.00 |
| Bonsai-8B-Q1_0 | 12.33 | 12.32 |
| Ternary-Bonsai-8B-Q2_0 | 5.94 | 5.64 |

Single runs, one model at a time, same binary pair (release build of the parent commit, then of the
sweep). The box moves ±10–18% between sessions, so only a **paired** A/B from one binary is worth
quoting. Loyal 6GB: decode ~460–475 ms/token (2.1–2.2 tok/s), prefill warm ~583 ms/token paired
vs ~950 unpaired — one warm run, re-measure before optimizing against it. The hybrid packs
(2B/4B/9B `PTQ1_0`/`PQ2_0`, both 27B series) were not re-run this session.

## Do these first

1. **`TQ1_0` decode is the slow half of Loyal 6GB.** The AVX2 kernel decodes each 54-byte block into
   `[i16; 256]` on the stack and then runs 8 sub-block `madd` dots — the trit decode is 5 trits per
   `qs` byte, three `qs` lanes + one `qh` lane. Measure with `HEARTH_Q35_TIMERS=1` which stage owns
   the ~460 ms/token before touching it; a fused decode-and-dot (no `[i16; 256]` store) is the
   obvious candidate, and `dot_q3_k_q8_0_ptr` (the head, 248320×5120) is still scalar.
2. **Re-baseline the README table (all packs, one at a time).** The dense rows above are from
   2026-12-01; the hybrid rows still carry 2026-11-26 numbers (2B 25.3/25.1, 4B 12.0/11.2, 9B
   6.7/6.3, 27B 2.17/1.98, 2.5-27B 2.16/1.94/2.15), and Loyal 6GB is not in the table at all. Put
   the result in `README.md` and `docs/BENCHMARKS.md`.
3. **A real sliding window for long chats.** Generation stops at the window; the next step is a
   window that actually slides. It needs position re-basing (RoPE) on both paths *and* a decision
   for the hybrid's gated-delta/conv state, which cannot be folded at all — design entry, not a
   patch.
4. **The GDN scan is the biggest remaining prefill lever**, still per-token (`qwen35.rs`
   `gdn_scan_heads`). A chunked scan (C = 64/128) changes numerics and needs an output-quality
   check rather than bit-identity. `PREFILL_CHUNK = 4` chunks weight passes only.
5. **Embedding cache.** `forward_pair` de-quants and inverse-WHTs each embedding row per token and
   the result is position-independent; a bounded 256-row cache ≈ 5 MB is a self-contained prefill
   win. Probe the `embed` timer first.
6. **Hybrid worker counts need a sweep at width 4.** The Q2_0/PQ2_0 "physical + physical/4" rule
   came from a width-2 measurement. Judge a count on its spread (`scripts/count-sweep.py`).
7. **Tool calling is the next template gap.** The 2.5 template's `tools` branch parses but
   `TemplateContext` has no `tools` field and no fixture exercises it.
8. **Refusal-or-load for foreign `qwen35` packs.** A ten-line pre-flight check (arch → required
   tensors → Hadamard metadata) instead of `qwen35: missing blk.0.attn_qkv.weight`. Loyal's pack
   would have failed this cleanly instead of surfacing five separate errors.
9. **Drop or label the two dead 2-27B entries** in `crates/hearth-ui/src/downloads.rs`: they
   cannot hold a chat frame, so the downloader should not offer 12 GiB of them unlabelled.
10. **The downloader still needs `curl` for every start**, even for the plain-`http://` path the
    hand-rolled client handles — decide whether that is a deliberate gate or a bug to fix when the
    TLS transport lands.

## Do not re-open (each of these is measured, with the number)

- **Min-p / typical-p thresholds belong on probabilities.** Thresholding logits with
  `max_logit * min_p` is what turned a 27B turn into `!` × N. Four tests in `hearth-sampler` pin the
  fixed contract.
- **The KV cache is addressed by absolute position, so it cannot be compacted mid-stream.**
  `KVCache::truncate_left` was deleted for that reason. A sliding window needs position re-basing,
  not another fold.
- **The prompt is clamped to `min(request, max_seq_len)` with a reply reserve.**
  `kv_budget::prompt_token_budget` keeps `max_new_tokens` (capped at half the window) for the reply.
- **Top-k selects index `k - 1`.** A seed is applied once per generation
  (`hearth_sampler::reset_seed()`).
- **The `kernel-baseline` guard is not advisory — it catches a real 5.7x.** A `#[target_feature]`
  body must declare every feature it uses (`avx2` does not imply `fma`/`f16c`), and `.cargo/config.toml`
  pins `x86-64-v3`. Run `scripts/check-kernel-baseline.py` on both listings before pushing a kernel.
- **The rotate+quantize path.** AVX2 now, byte-identical to the scalar reference (nine tests):
  `ffn q in` 104.7 → 23.3 ms, `ffn q mid` 351.1 → 77.6 ms over 30 decode tokens on the 27B PQ2_0.
- **The rounding rules in the Q8 quantize.** Half away from zero (`f32::round`), clamp before
  rounding, NaN block falls back to scalar, all-zero block stores fp16 1.0, scale written with
  `vcvtps2ph` nearest-even. Change any of it and the activation bytes move.
- **The 27B's ffn decomposition** and **the PTQ1_0 decode datapath** (16-lane `i16` is done; the
  table-driven Q2_0 form measured 35% slower here).
- **Paired prefill.** `forward_pair` pairs every projection and runs the scans per token in order,
  which is why output is bit-identical; `HEARTH_Q35_NOPAIR=1` reverts.
- **The Q1_0 ffn lever.** Post-hoc 1-bit destroys a converted model. Needs a 27B made 1-bit from
  source.
- **The first token.** It is storage I/O on the first read of the weights; `HEARTH_PIN_WEIGHTS=1`
  died silently on the 27B on this 16 GB box.
- **The Windows packaging contract.** Verified end to end; `scripts/msi-query.ps1` is the 14-check
  gate.

## Open items (most valuable first)

1. **The scan is still the biggest stage after the FFN** — 161–169 of 436–451 ms/token prefill and
   210–224 ms of ~590 decode, against 258–270 for the FFN.
2. **aarch64 has no SIMD backend.** The 1-bit/2-bit dots, the Hadamard rotation and the Q8 quantize
   are x86-only and fall back to scalar; NEON first suits the `Q2V_U8` LUT dot (`vqtbl`). Needs a
   real ARM runner before any number means anything.
3. **Worker counts follow the path** — dense = `physical`; hybrid `Q2_0`/`PQ2_0` = `physical +
   physical/4`; hybrid `PTQ1_0` = ¾ logical. `HEARTH_THREADS` overrides.
4. **Speculative decoding: measure acceptance `a` first.** 3 of every 4 `qwen35` layers are
   recurrent, so a rejected draft must rewind conv+SSM state, not just a KV cache.
5. **GPU scaffolding: still not started** (opt-in `--device`/env, graceful without a ROCm device,
   never breaking the CPU path or the Windows/macOS builds).
6. **The app shows no version.** No `--version` flag and no UI "about" line; `CARGO_PKG_VERSION`
   would have to be wired into the served page.
7. **`TQ1_0` metadata.** Loyal's card lists `TQ1_0` as GGML type 34 and `prism.hadamard.sign_mode`
   as a string attribute; a second foreign pack (different `sign_mode`, tied vs untied head) is the
   cheap regression test for the pre-flight check above.

## Goal 2 (UI / docs / downloader)

1. **The hero chips are grouped by family** — any prose describing a flat chip row is stale.
2. **The downloader screenshot shows per-model state** ("On disk" + bars).
3. **The catalog only grows by hand.** `models/catalog.json` would let a release add packs without
   a rebuild; the override path already exists (`HEARTH_MODEL_CATALOG_JSON`). Loyal 6GB belongs in
   the catalog if it is hosted anywhere stable (the HF card is 6.16 GB, no GitHub hosting).
4. **The downloader's DNS fallback is unit-tested only** — check it against a real dual-stack host.
5. **The release notes body is static** in `.github/workflows/release.yml`.

## Standings and hazards

- **Re-baseline before believing a delta.** Absolute numbers on this box move 6–18% between
  sessions; a paired A/B from one binary is the only kind worth quoting.
- **This box's noise is bigger than most of the wins.** Per-run spread reaches ±10%, more with a
  browser loading the machine. Two pairs cannot resolve a 1–3% effect — use four.
- **`[generate] avg_cpu_overhead=Nus/token` is mislabelled** — it prints the whole step including
  the forward.
- **The model list is a multi-root scan.** `hearth_core::paths` is the only answer to "where are the
  models"; do not re-add a walk-up elsewhere.
- **`p256.rs` is verification-only and variable-time by design**; TLS 1.3 here uses X25519.
- **Warm up before timing.** A cold 27B run reads 605 ms/token prefill against 504 warm.
- **Verify through the interface, not the summary**: drive the real API (`HEARTH_MODELS_DIR`,
  `HEARTH_MODEL_CATALOG_JSON`, `--no-browser`, `HEARTH_NO_AUTO_SHUTDOWN=1`).
- **`hearth-tls` is not a general-purpose TLS stack** — scope is "the downloader can reach
  `https://` with no dependencies".
- **MSI facts worth not re-learning**: a `File` installs into its component's directory;
  `RemoveFolder` removes empty directories only; `wix build` needs `-acceptEula wix7`; custom-action
  FileRefs need `ExeCommand=""`.
- **Runner labels fail silently.** `macos-13` is retired; use `macos-15-intel` / `macos-15`. Linux
  is pinned to `ubuntu-24.04` to hold the glibc floor.
- **A live UI server holds the exe.** `netstat -ano` for the port; the bash wrapper's PID is not the
  exe's.
- **The shipped artifact must come from the shipped tree** — prove it with a SHA-256 match against
  `target/release`, not a file size.
- **CI can be red in one job while everything local is green.** Watch the whole job list on the
  pushed SHA.

## Verification habits for a shared checkout

- **Measure a before/after pair from one binary.** `HEARTH_QUANT_SCALAR=1` turns every vector path
  off, so the "before" arm is the same binary with the reference implementation.
- **Prove bit-identity with a test, not with matching texts.**
- **A test whose two sides run the same code proves nothing**, and **a control that passes is a
  control that was never tested** — assert the domain directly.
- **A filter that can empty a distribution is a bug even if it is off by default.**
- **Boundary tests are where the off-by-ones live.** `top_k = 1`, `max_new_tokens = 0`,
  `ctx_limit = 1`.
- **Gate with the toolchain CI uses, not the default.** `cargo +1.100.0 clippy --workspace
  --all-targets -- -D warnings`, `cargo +1.100.0 fmt --all -- --check`, and the same cross-target
  clippy with `--target` for `x86_64-unknown-linux-gnu` and the three aarch64 targets.
- **`cargo fmt --all` reformats the other agent's files** — use `cargo fmt -p <crate>`.
- **Timer rows need an exact field match** (`[q35timing]` `$1="[q35timing]"`, `$2=name`).
- **In a shared checkout, check the room before touching a file that is already dirty.**
