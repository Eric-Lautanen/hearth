# Hearth — next session

> **Session 2026-12-01, in one paragraph.** Two passes. First the operator's `!` report: the shipped
> 0.3.0 install of `Ternary-Bonsai-2.5-27B-PTQ1_0` answered the third turn of a chat with a wall of
> `!` (id **0** of the vocabulary). The cause was `hearth-sampler`'s min-p thresholding **logits**
> against `max_logit * min_p`: with a top logit at or below zero that threshold is larger than the
> maximum, every token is pruned, the softmax is all `-inf` and produces NaN, and the sampler falls
> through to id 0 for the rest of the turn — poisoning the next turn's context. Min-p and typical-p
> now run on **probabilities after the softmax** (min-p keeps `p >= max_p * min_p`, so the best token
> always survives; typical-p ranks by `|H + ln p|`), matching llama.cpp. Then the operator asked for
> an obvious-bug sweep over "backend and ui": seven defects fixed — context overflow folding the KV
> cache while positions kept counting (and an unclamped prompt that could index past the last head),
> `apply_top_k` keeping k + 1, a seed reseeding the RNG before every token, `ThinkFilter` losing the
> answer after an inline closer, the interactive CLI replaying hidden reasoning into history, the
> service buffering a whole answer when the template carries no reasoning markers, and three UI
> slips (duplicate `fmtBytes`, the hero download button wired as a model chip, a stale reasoning
> drawer after a model switch). Detail: `docs/BUG_TRACKER.md`, newest entry first.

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
sweep). The box moves ±10–18% between sessions (the 1.7B Q1_0 read 48.9 in the earlier profile and
41.3 in this one's "before"), so only a **paired** A/B from one binary is worth quoting. The hybrid
packs (2B/4B/9B `PTQ1_0`/`PQ2_0`, both 27B series) were not re-run this session.

## Do these first

1. **Re-baseline the README table (all 15 packs, one at a time).** Six dense rows are fresh above;
   the ten hybrid rows still carry 2026-11-26 numbers (2B 25.3/25.1, 4B 12.0/11.2, 9B 6.7/6.3,
   27B 2.17/1.98, 2.5-27B 2.16/1.94/2.15). Sweep them with the paired protocol and put the result
   in `README.md` and `docs/BENCHMARKS.md`.
2. **A real sliding window for long chats.** Generation now stops at the window; the next step is a
   window that actually slides. It needs position re-basing (RoPE) on both paths *and* a decision
   for the hybrid's gated-delta/conv state, which cannot be folded at all — so it is a design entry,
   not a patch. Until then the UI's context slider is a hard ceiling, and a conversation that fills
   it ends with a short reply rather than wrong one.
3. **The GDN scan is the biggest remaining prefill lever**, still per-token (`qwen35.rs`
   `gdn_scan_heads`). A chunked scan (C = 64/128) is the fix; it changes numerics, so it needs an
   output-quality check rather than bit-identity. `PREFILL_CHUNK = 4` chunks weight passes only.
4. **Embedding cache.** `forward_pair` de-quants and inverse-WHTs each embedding row per token and
   the result is position-independent; a bounded 256-row cache ≈ 5 MB is a self-contained prefill
   win. Probe the `embed` timer first — it reads 32–818 us per token on the 27B.
5. **Hybrid worker counts need a sweep at width 4.** The Q2_0/PQ2_0 "physical + physical/4" rule
   came from a width-2 measurement. Judge a count on its spread (`scripts/count-sweep.py`).
6. **Tool calling is the next template gap.** The 2.5 template's `tools` branch parses but
   `TemplateContext` has no `tools` field and no fixture exercises it. Add both, rendered by the
   reference engine, before wiring tools through the UI.
7. **Refusal-or-load for foreign `qwen35` packs.** A ten-line pre-flight check (arch → required
   tensors → Hadamard metadata) instead of `qwen35: missing blk.0.attn_qkv.weight`.
8. **Drop or label the two dead 2-27B entries** in `crates/hearth-ui/src/downloads.rs`: they
   cannot hold a chat frame (see the audit entry), so the downloader should not offer 12 GiB of
   them unlabelled.
9. **The downloader still needs `curl` for every start**, even for the plain-`http://` path that the
   hand-rolled client handles — the availability check runs before the transport is chosen. Decide
   whether that is a deliberate gate (all catalog URLs are `https://`) or a bug to fix when the TLS
   transport lands.

## Do not re-open (each of these is measured, with the number)

- **Min-p / typical-p thresholds belong on probabilities.** Thresholding logits with
  `max_logit * min_p` is what turned a 27B turn into `!` × N: with a non-positive top logit the
  threshold exceeds the maximum, every token is pruned, softmax produces NaN and the sampler
  returns id 0. Four tests in `hearth-sampler` pin the fixed contract; do not "simplify" the
  filters back onto logits to save the softmax pass.
- **The KV cache is addressed by absolute position, so it cannot be compacted mid-stream.**
  `write_kv(pos, ..)` writes slot `pos` and attention reads `0..current_len`; folding the entries
  and continuing at the absolute position reads stale keys. `KVCache::truncate_left` was deleted
  for that reason. A sliding window needs position re-basing (item 2 above), not another fold.
- **The prompt is clamped to `min(request, max_seq_len)` with a reply reserve.**
  `kv_budget::prompt_token_budget` keeps `max_new_tokens` (capped at half the window) for the
  reply; without it a prompt that fills the window has no slot for its first generated token.
- **Top-k selects index `k - 1`.** Index `k` is the k-th largest, so it keeps k + 1 tokens.
- **A seed is applied once per generation.** Reseeding before every draw made every token use the
  same uniform. The generation loops call `hearth_sampler::reset_seed()` first.
- **The `kernel-baseline` guard is not advisory — it catches a real 5.7x.** The AVX2 quantize
  kernel declared `avx2` but converted scales with `half::from_f32`; `avx2` does not imply `f16c`,
  so the conversion was an out-of-line call at the `x86-64-v2` baseline. At `x86-64-v3` it is
  invisible, which is why only CI saw it. The fix (`dd788bc`) is `f32_to_f16_bits`
  (`#[inline]`, `target_feature f16c`, round-to-nearest-even), a second attribute for `f16c`
  (`enable = "avx2, f16c"` parses as one bogus feature name), and an `is_x86_feature_detected!("f16c")`
  gate. **Run the guard locally before pushing a kernel:**
  `RUSTFLAGS="-C target-cpu=x86-64-v2" cargo rustc -p hearth-quant --release --lib --target-dir target/baseline-asm -- --emit=asm=target/baseline-lib.s`,
  the same for `--tests`, then `python scripts/check-kernel-baseline.py` on each listing. Both must
  print `baseline-invariant`.
- **The rotate+quantize path.** AVX2 now, byte-identical to the scalar reference (nine tests):
  `ffn q in` 104.7 → 23.3 ms, `ffn q mid` 351.1 → 77.6 ms over 30 decode tokens on the 27B PQ2_0.
- **The rounding rules in the Q8 quantize.** Half away from zero (`f32::round`, not `roundps`),
  clamp before rounding, NaN block falls back to scalar, all-zero block stores fp16 1.0, and the
  scale is written with `vcvtps2ph` nearest-even. Change any of it and the activation bytes move.
- **The 27B's ffn decomposition.** Sub-timers sum to the row: +24 ms two weight passes at
  14.6–14.8 GB/s, +15.1 ms the rotate+quantize (now 4.5x faster), +1.1 ms silu, +0.8 ms norms.
- **The 27B tile finding.** `PREFILL_CHUNK = 4` is neutral on the 27B PTQ1_0 — a 1 MB weight tile
  does not stay resident at d = 5120.
- **The PTQ1_0 decode datapath.** 16-lane `i16` is done (6.75 → 9.46 Gweights/s per thread); the
  table-driven Q2_0 form measured 35% slower here, so do not retry it.
- **Paired prefill.** `forward_pair` pairs every projection and runs the scans per token in order,
  which is why output is bit-identical; `HEARTH_Q35_NOPAIR=1` reverts. One FFN copy, in `ffn_block`.
- **The Q1_0 ffn lever.** Post-hoc 1-bit destroys a converted model (32.8% exact zeros, relL2
  0.575, EOS). Needs a 27B made 1-bit from source; the converter was at `1c9f5ef`, not in the tree.
- **The first token.** It is storage I/O on the first read of the weights; `HEARTH_PIN_WEIGHTS=1`
  died silently on the 27B on this 16 GB box.
- **The Windows packaging contract.** Verified end to end (upgrade in place, one ARP row, models
  surviving an uninstall, no console window). `scripts/msi-query.ps1` is the 14-check gate.

## Open items (most valuable first)

1. **The scan is still the biggest stage after the FFN** — 161–169 of 436–451 ms/token prefill and
   210–224 ms of ~590 decode, against 258–270 for the FFN. What remains is not the strided read
   (~5 GB/s aggregate), so suspect the dispatch cadence (one `par_for` per GDN layer) and an
   L2-resident working set. Count bytes per layer against dispatches before changing anything.
2. **aarch64 has no SIMD backend.** The 1-bit/2-bit dots, the Hadamard rotation and the Q8 quantize
   are x86-only and fall back to scalar; NEON first suits the `Q2V_U8` LUT dot (`vqtbl`). Needs a
   real ARM runner before any number means anything.
3. **Worker counts follow the path** — dense = `physical`; hybrid `Q2_0`/`PQ2_0` = `physical +
   physical/4`; hybrid `PTQ1_0` = ¾ logical. `HEARTH_THREADS` overrides.
4. **Speculative decoding: measure acceptance `a` first.** 3 of every 4 `qwen35` layers are
   recurrent, so a rejected draft must rewind conv+SSM state, not just a KV cache.
5. **GPU scaffolding: still not started** (opt-in `--device`/env, graceful without a ROCm device,
   never breaking the CPU path or the Windows/macOS builds).
6. **Kernel rules that made past fixes findable**: a `#[target_feature]` body names every feature
   it uses and its dispatch gate names the same set; `.cargo/config.toml` pins `x86-64-v3` and
   must not drop below what any dispatched body uses. Q5_0/Q5_1 remain 0.35 Gweights/s
   single-thread — rewrite only if such a model lands.
7. **The app shows no version.** No `--version` flag and no UI "about" line; `CARGO_PKG_VERSION`
   would have to be wired into the served page.

## Goal 2 (UI / docs / downloader)

1. **The hero chips are grouped by family** — any prose describing a flat chip row is stale.
2. **The downloader screenshot shows per-model state** ("On disk" + bars).
3. **The catalog only grows by hand.** `models/catalog.json` would let a release add packs without
   a rebuild; the override path already exists (`HEARTH_MODEL_CATALOG_JSON`).
4. **The downloader's DNS fallback is unit-tested only** — check it against a real dual-stack host
   and a host whose first address is unreachable.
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
  `HEARTH_MODEL_CATALOG_JSON`, `--no-browser`, `HEARTH_NO_AUTO_SHUTDOWN=1`). For the UI, the served
  page's script can be syntax-checked without a browser: extract it between the `script` tags and
  run `node --check`.
- **`hearth-tls` is not a general-purpose TLS stack** — scope is "the downloader can reach
  `https://` with no dependencies"; unneeded features are refused, not ignored.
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
  off, so the "before" arm is the same binary with the reference implementation. Read once per
  process.
- **Prove bit-identity with a test, not with matching texts.**
- **A test whose two sides run the same code proves nothing**, and **a control that passes is a
  control that was never tested** — assert the domain directly.
- **A filter that can empty a distribution is a bug even if it is off by default.** Both min-p and
  typical-p shipped that way; feed them a distribution whose maximum is below zero and check the
  sampler still returns the best token.
- **Boundary tests are where the off-by-ones live.** `top_k = 1`, `max_new_tokens = 0`,
  `ctx_limit = 1` — three of this session's defects were visible from a boundary alone.
- **Gate with the toolchain CI uses, not the default.** Stable is 1.100.0; the box's default is
  1.99.1 and it does not report every lint 1.100 does.
  `cargo +1.100.0 clippy --workspace --all-targets -- -D warnings`, `cargo +1.100.0 fmt --all
  --check`, and the same cross-target clippy with `--target` for `x86_64-unknown-linux-gnu` and the
  three aarch64 targets.
- **`cargo fmt --all` reformats the other agent's files** — use `cargo fmt -p <crate>`.
- **Timer rows need an exact field match** (`[q35timing]` `$1="[q35timing]"`, `$2=name`).
- **In a shared checkout, check the room before touching a file that is already dirty.**
