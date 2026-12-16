# Hearth — next session

> **Session 2026-12-16, in one paragraph.** Operator asked what could speed up Loyal 6GB and said to
> implement it. First the box was not idle: an opencode agent chain kept respawning
> `models\target\debug\model.exe`; killing the chain dropped Loyal's numbers to ~380 ms/token decode
> and ~248 ms/token prefill on the quiet box — the 2026-12-02 figures (460–475 / 583) were a
> loaded-machine snapshot. Three kernel changes landed: `tq1_0.rs` AVX2 kernels rewritten with fused
> decode (no `[i16; 256]` buffer, `mulhi_epu16` trit extraction, one `vcvtph2ps` for the eight
> sub-block scales, `qh` via a 4-byte replicate + lane multipliers); a new quad-token
> `dot_tq1_0_q8_0x4_ptr`/`_avx4` (bit-identical to four singles) wired through `pool.rs`
> (`DotFn4`, quad→pair→single in `batched_rows_chunk`) and `qwen35.rs::mm_batched` for
> `PREFILL_CHUNK = 4`; and `dot_q3_k_q8_0_avx2` for the `Q3_K` head (tolerance-equal, not
> bit-identical). `benchk` single-thread: `TQ1_0` 1.32 scalar → 2.53 avx2 → 3.55 x2 → 4.58 x4
> token-equiv GB/s; `Q3_K` 2.23 → 2.95 GB/s. Paired binary A/B (x4 vs x2, 4 alternating pairs,
> 63-token prompt): warm prefill 248.6 vs 293.5 ms/token (~15%), decode unchanged, greedy output
> byte-identical ("2+2 equals 4."). Gates green, baseline guard clean on both listings.
>
> **Earlier (2026-12-02).** `LoyalAI/loyal-6gb` brought into hearth: `TQ1_0` block geometry
> (256 elements, 54 bytes), `tq1_0.rs` (dequant, scalar/AVX2/paired dots), `Q2_K`/`Q3_K` dequant
> rewrite + `dot_q3_k_q8_0_ptr`, `explicit-post` Hadamard sign mode, `nextn_predict_layers`
> subtracted from `n_layers`, Jinja `{% generation %}`. Detail: `docs/BUG_TRACKER.md`, newest
> entry first.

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
quoting. Loyal 6GB, quiet box 2026-12-16: decode ~380 ms/token (2.6 tok/s), warm prefill
~248 ms/token with the quad kernel vs ~293 ms/token with paired only (63-token prompt, temp 0,
alternating release binaries from one tree). Decode stage split: gdn/attn ~35%, ffn ~58%
(gate/up ~37%, down ~19%), head ~7%. Prefill split: gdn/attn ~37%, ffn ~53%, head ~9%. The hybrid
packs (2B/4B/9B `PTQ1_0`/`PQ2_0`, both 27B series) were not re-run this session.

## Do these first

1. **The GDN scan is the biggest remaining prefill lever**, still per-token (`qwen35.rs`
   `gdn_scan_heads`). A chunked scan (C = 64/128) changes numerics and needs an output-quality
   check rather than bit-identity. `PREFILL_CHUNK = 4` chunks weight passes only.
2. **Re-baseline the README table on a quiet box (all packs, one at a time).** The dense rows are
   from 2026-12-01; the hybrid rows still carry 2026-11-26 numbers, and every number taken while
   `model.exe` was respawning is suspect. Put the result in `README.md` and `docs/BENCHMARKS.md`.
3. **A real sliding window for long chats.** Generation stops at the window; the next step is a
   window that actually slides. It needs position re-basing (RoPE) on both paths *and* a decision
   for the hybrid's gated-delta/conv state, which cannot be folded at all — design entry, not a
   patch.
4. **Embedding cache.** `forward_pair` de-quants and inverse-WHTs each embedding row per token and
   the result is position-independent; a bounded 256-row cache ≈ 5 MB is a self-contained prefill
   win. Probe the `embed` timer first.
5. **Hybrid worker counts need a sweep at width 4.** The Q2_0/PQ2_0 "physical + physical/4" rule
   came from a width-2 measurement. Judge a count on its spread (`scripts/count-sweep.py`).
6. **The quad-token kernel exists for `TQ1_0` only.** `PQ2_0`/`PTQ1_0`/`Q1_0_G128`/`Q2_0G64`
   still pair (two passes per `PREFILL_CHUNK = 4`). A generic quad arm in those kernels is the same
   shape as `dot_tq1_0_q8_0x4_ptr`; measure whether the dot part is large enough to pay before
   writing it (`benchk` token-equivalent GB/s is the harness).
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
- **The TQ1_0 kernel shape.** Fused decode (no `[i16; 256]` buffer), `mulhi_epu16(t, 0x0300)` for
  the trit extract, one `vcvtph2ps` per 8 sub-block scales, and a quad-token arm wired through
  `pool::DotFn4` — measured 1.32 scalar → 2.53 avx2 → 3.55 x2 → 4.58 x4 token-equiv GB/s. The
  single/paired/quad kernels are all bit-identical to scalar (tests pin it); `HEARTH_QUANT_SCALAR=1`
  covers all three. Do not reintroduce a stack-buffer decode.
- **`Q3_K` AVX2 is tolerance-equal, not bit-identical.** `dot_q3_k_q8_0_avx2` accumulates in vector
  lanes and folds the 16 group scales up front; the scalar reference sums per group. Only the head
  uses it, so logits move within 1e-5 relative — if bit-identity is ever required, that is the
  trade to re-make (the bit-identical lane-sum version measured ~2.52 vs ~2.4–2.56 and was dropped).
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
- **Check what else is running before timing.** A respawning `models\target\debug\model.exe` (an
  opencode agent chain: `opencode-cli` → `opencode-pty` → powershell → `cargo run models/Cargo.toml
  -- train`) contaminated the 2026-12-02 Loyal numbers by ~20–30% (decode 465 → 380 ms/token once
  killed). Trace the parent chain (`Get-CimInstance Win32_Process`), kill the whole chain, and
  verify nothing respawns before quoting a number.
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
