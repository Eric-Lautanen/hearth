# Changelog

Releases are built from a tag by `.github/workflows/release.yml`, which produces
one installer or archive per platform (Windows zip + MSI, Linux tarball, macOS
`.app`) and publishes them with `SHA256SUMS`. `0.x` means the CLI flags and the
HTTP API can still move between minor versions.

## [Unreleased]

### Added

- **Loyal 6GB (`LoyalAI/loyal-6gb`) support.** `TQ1_0` ternary blocks (256 elements, 54 bytes) are
  now read, dequantized, and dotted with scalar, AVX2+F16C, and paired/quad-token prefill kernels
  (`hearth-quant/src/tq1_0.rs`), and dispatched from `qwen35`. `prism.hadamard.sign_mode =
  explicit-post` (WHT then signs) is parsed alongside `explicit`/`identity`, an unfolded
  `output.weight` is left unrotated, `nextn_predict_layers` MTP blocks are no longer counted as
  layers, and Jinja `{% generation %}` blocks render natively.

### Changed

- **Faster ternary kernels for Loyal 6GB.** The `TQ1_0` AVX2 kernel decodes each trit plane
  straight into registers (no `[i16; 256]` stack buffer, `mulhi_epu16` trit extraction, one
  `vcvtph2ps` for the eight sub-block scales), a quad-token kernel (`dot_tq1_0_q8_0x4_ptr`, wired
  through the pool's new `dot_fn4`) decodes a weight block once per four-token prefill chunk, and
  the `Q3_K` output head has an AVX2 kernel. Single-thread `benchk`: `TQ1_0` 2.15 → 2.53 GB/s
  (quad 4.58 token-equivalent), `Q3_K` 2.23 → 2.95 GB/s; Loyal 6GB warm prefill ~293 → ~248
  ms/token in a paired binary A/B.

### Fixed

- **`TQ1_0`/`TQ2_0` block geometry** (256 elements per block, 54/66 bytes — was 32/34) and the
  **`Q2_K`/`Q3_K` dequantizers**, which now match the reference layouts; `Q3_K` also has a `q8_0`
  dot for the output head.

## [0.3.1] - 2026-12-01

### Fixed

- **Multi-turn chat no longer collapses into `!!!!!!!!`.** `hearth-sampler`'s min-p
  compared logits against `max_logit * min_p`; when the winning logit was zero or
  negative that threshold sat above the maximum, pruning every token, so the softmax
  produced NaNs and the sampler returned id 0 (which is `!` in the Ternary Bonsai 2.5
  vocabulary) for the rest of the turn. Min-p and typical-p now run on probabilities
  after the softmax, where min-p always keeps the best token and typical-p keeps the
  tokens nearest the distribution's entropy. Four regression tests cover the empty-
  distribution cases.
- **Generation stops at the context window instead of corrupting the KV cache.** Past the window
  the decode loops folded each cache down to 64 entries and kept writing at absolute positions,
  which mixed stale keys into attention and could index past the last head on dense models (whose
  prompt was not clamped to the allocated `max_seq_len`). The prompt now keeps room for the reply
  and decode stops cleanly when the window is full.
- **Top-k no longer keeps k + 1 tokens**, and **a fixed seed no longer reseeds the RNG before every
  token** (which made every draw use the same uniform).
- **The interactive CLI records the visible reply in history**, not the raw token, so hidden
  reasoning markers no longer go back to the model on the next turn. The reasoning filter also
  handles a token that opens and closes a block in one piece.
- **Models whose chat template has no reasoning markers stream again** — the service held the whole
  answer back until the stream ended.
- **UI**: removed a dead duplicate `fmtBytes`; the download button in the empty-state hero no longer
  triggers the model-chip handler; switching models clears the stale reasoning drawer.

## [0.3.0] - 2026-11-26

Prefill throughput, a portability pass, and a web UI cleanup. Every new vector
path keeps a byte-identical scalar reference, and all artifacts carry the same
version number.

### Added

- **AVX2 Q8 activation quantize and Hadamard rotation** in `hearth-quant`, each
  with a `to_bits()` equality test against its scalar reference. The forward
  rotation is sign-then-WHT, the inverse is WHT-then-sign, and normalization is
  a single `1/sqrt(n)` at the end. `HEARTH_QUANT_SCALAR=1` turns every vector
  path off in one binary, so A/B runs need no rebuild.
- **Paired-token `Q2_0_G64` prefill kernel**: one weight-row LUT expansion
  shared by two activation rows, each token keeping its own accumulation order,
  so the result is bit-identical to two single dots.
- **Intel macOS is type-checked on every PR**: `macos-latest` is arm64, so
  `x86_64-apple-darwin` joins the Ubuntu cross-check matrix alongside the
  aarch64 targets.
- **Chat file attachments**: the composer has a `+` picker with no extension
  filter; pasted files and long text become one-shot attachment chips.
  `POST /api/attach` takes raw bytes up to 4 MiB, and the server inlines UTF-8
  text up to 40k characters into the prompt while describing binary files by
  name and size instead of feeding their bytes to the model.

### Changed

- Qwen3.5 prefill batches four tokens instead of two. The pool already walks
  weights in 1 MB tiles with the token loop inside the tile, so the extra rows
  reuse a resident tile instead of going back to DRAM.
- The model picker is ordered and grouped by family, controls have labels and
  ARIA names, and the hero chips have a grouped layout.
- Version bumped from 0.2.0 to 0.3.0 across all ten workspace crates,
  `Cargo.lock` and both macOS `Info.plist` version keys.

### Fixed

- Stale benchmark prose that called `[generate] avg_cpu_overhead` overhead when
  it includes the forward pass. The README now also warns that absolute tok/s
  cells drift 6-18% between sessions.
- aarch64-only warnings from bindings used only by the x86 tests.
- Stale comments in `qwen35.rs` and `pool.rs` that still described width-2
  prefill and a missing paired kernel.

### Performance

Alternating same-session pairs on the Ryzen 7 8840HS box: the paired Q2_0
kernel took the 2.5-27B Q2_0 prefill from 496.67 to 338 ms/token; four-token
prefill cut the 2-1.7B PTQ1_0 case by 15.6% and was neutral on the 27B at
d 5120. Absolute numbers drift between sessions, so `docs/BUG_TRACKER.md`
holds the paired measurements and the reverted attempts.

## [0.2.0] - 2026-10-17

The release machinery, the Windows installer, and a hardening pass over the
quant kernels, the TLS client and the local HTTP surface.

### Added

- **Windows MSI installer** (`packaging/windows/hearth.wxs`, WiX 7): per-user, so
  it installs to `%LOCALAPPDATA%\Programs\Hearth` and uninstalls with no UAC
  prompt, with a two-page wizard whose checkboxes choose a Desktop shortcut and
  whether Hearth opens when setup finishes. Carries a Start-menu folder, an
  Add/Remove Programs entry with icon and publisher URL, and an upgrade identity
  that replaces a newer install rather than stacking beside it.
- **Release workflow** (`.github/workflows/release.yml`): five runners
  (Windows, Linux x86_64 and arm64, macOS x86_64 and arm64) build, smoke-test
  the binary on each, package, sign when signing secrets exist, and publish to a
  tagged GitHub release together with `SHA256SUMS`. A `workflow_dispatch` run
  builds and uploads exactly the same artifacts and stops before publishing.
- **macOS bundle and Linux archive**: `scripts/package-macos.sh` assembles
  `Hearth.app` (version-stamped `Info.plist`, `.icns`, `plutil`-checked); the
  Linux tarball ships `hearth.desktop` and the icon beside the binaries.
- **Packaging verification**: `scripts/msi-query.ps1` prints the MSI tables and
  runs fourteen checks against them, exiting non-zero when one fails; the
  packaging README records the install/uninstall matrix with measured results.
- **Icons**: `resources/hearth.ico`, `hearth-setup.ico` and `hearth.icns`,
  generated from `resources/hearth.svg` by `scripts/make-icons.py`.
- **Hand-rolled TLS**: DER and X.509 reading, chain building, name matching, leaf
  purpose, `basicConstraints`/`pathLenConstraint`/`keyCertSign`, P-256/ECDSA and
  RSA (PSS and PKCS#1 v1.5), caller-supplied CRLs, and key rollover — each rule
  proven by a test that removes it.
- **Local HTTP hardening**: a loopback host gate, a foreign-origin block, and an
  opt-in API token.

### Changed

- `hearth-ui` is a **GUI-subsystem binary on Windows** and gives every child it
  spawns (`CREATE_NO_WINDOW`) no console window: neither it nor the engine
  service flashes a window, while a Terminal launch still shows logs.
- x86_64 release builds pin `x86-64-v3`, and every `#[target_feature]` kernel
  body declares the features it uses, so dispatched kernels inline instead of
  running as per-instruction calls.
- Q2_0 dispatches the AVX2 LUT kernel first; the Q1_0 VNNI kernel is dispatched
  at all (it had only ever been declared); the dense-prefill worker count is
  machine-derived and shareable with the tests.
- Version bumped to 0.2.0 across the workspace and the macOS `Info.plist`, so
  artifacts and the installer can no longer disagree about what they are.

### Fixed

- A kernel that reached for `fma`/`f16c` without declaring them ran ~5.7x slower
  on the 1.7B Q1_0 dot path while the dispatch banner still reported `avx2`.
- Every `#[allow(...)]` in the workspace, each by fixing its cause.
- The MSI's `models/` note installed beside the executables instead of in
  `models/` (a `File` lands in its component's directory).
- The batched-prefill "cliff" reported earlier was mostly ambient machine load,
  not code; the measurement and the doc were corrected.
- Setups built without a modern installer version silently failed at launch
  conditions on this machine; the floor is now declared and enforced.

### Performance

Measured one model at a time on the Ryzen 7 8840HS test box, 50 tokens, temp 0:
1.7B Q1_0 46.7, 1.7B Q2_0 23.6, 4B Q1_0 23.6, 4B Q2_0 12.2, 8B Q1_0 13.0,
8B Q2_0 6.2 tok/s. `docs/BUG_TRACKER.md` has the before/after for each change,
including the ones that were reverted.

## [0.1.0] - 2026-10-16

First tagged build: the Bonsai model family running on CPU (`Q1_0`, `Q2_0`), the
web chat UI with its model downloader, the terminal client, and the workspace
breakdown into `hearth-core`, `hearth-gguf`, `hearth-quant`, `hearth-tokenizer`,
`hearth-sampler`, `hearth-llm`, `hearth-compute`, `hearth-diffusion` and
`hearth-ui`.

[0.3.1]: https://github.com/Eric-Lautanen/hearth/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/Eric-Lautanen/hearth/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Eric-Lautanen/hearth/compare/v0.1.0...v0.2.0
