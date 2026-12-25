# Dense INT8 512+ Token Blocker — Root-Cause Checklist & Equivalence Harness (2026-12-25)

Reviewed 2026-12-25 against the current working tree. FP16 remains the production
default; the dense INT8 path stays unenabled until it passes this harness on the
validated model with `greedy_exact_match: true` and `max_q8_diff = 0`.

## Blocker Summary
Physical RX 9070 verification on `qwen4_dense_int8_coop.comp` showed:
- 5–10 token and 128–151 token prompts produce coherent output (short prompts byte-identical to FP16).
- 512+ token prompts (512 / 1024 / 2048 / 8192 / 16384) emit degenerate repeated `"!"` tokens while FP16 and INT8-no-ack remain coherent.

## Root-Cause Checklist
1. **`G_IQ4XS` scale omission — DISPROVEN (not a root cause):**
   - `shaders/qwen4_dense_int8_coop.comp:78` sets `wfac[...] = asymmetric ? quant.factors : vec2(quant.d, 0.0);`
     with `asymmetric = (fmt == G_Q4 || fmt == G_Q5)`. For `G_IQ4XS` (`fmt == 23`) that is correct:
     `shaders/compact_dot.glsl` loads IQ4_XS as d-only (`block.d` already includes the scale; see the
     `G_IQ4XS` branch and `finish_quant_dot`, which treats IQ4_XS like Q8). There is no separate
     `quant.factors.x` to drop. The original line reference (77) was also off by one.
2. **Multi-tile / epilogue / sentinel path (`token >= 128`) — Q8_0 CLEARED by measurement:**
   - The shipped harness runs Q8_0 across 128x128, 128x256, 128x512, 256x512 and an inv+residual
     case against an independent CPU reference, with a 64-word `0xDEADBEEF` OOB guard.
   - On the RX 9070 it passes 5/5 (max error 6.1e-5 … 1.8e-4, sentinel intact), so the Q8_0
     single-matrix epilogue, multi-tile addressing and OOB guards are correct. The 512+ blocker
     is **not** reproduced by the Q8_0 path.
   - The blocker therefore remains specific to the `Q4_K`/`Q5_K` asymmetric scale epilogue or to
     production dispatch/workspace masking — neither is established by the shipped Q8_0 cases.
3. **Branch hygiene before PR #23 merge:**
   - Drop untracked artifacts before review: `full.diff` and `codeonly.diff` are present at the
     repository root (generated local-agent diffs), and any `comp.spv` / `p8k-vulkan-capabilities.txt`
     / stale full-implementation patch must not enter the PR. The three files added by this patch are
     intended diagnostics/docs, not generated build output.

## Measured Results (2026-12-25)
Host-side, on the patched tree:
- GCC C11 static analysis (`-Wall -Wextra -Werror -Wpedantic -Wshadow -Wconversion -fanalyzer`): PASS, 0 warnings.
- AddressSanitizer + UndefinedBehaviorSanitizer (`--self-test-cpu`): PASS, no leaks/UB.
- Harness `--self-test-cpu` (multi-tile Q8_0 256x128, inv+residual, negative mismatch check): PASS.
- Hygiene scan (emails/local paths/citation tags) over the three new files: CLEAN.
- Existing Ruby policy suite (`test/prefill_int8_test.rb`): 28 runs / 94 assertions, 0 failures.

GPU, RX 9070 / RADV GFX1201, freshly compiled `qwen4_dense_int8_coop.spv`
(`bash diagnostics/p8k-dense-int8-equivalence.sh`):
- 5/5 dense INT8 Q8_0 equivalence cases PASS: 128x128 K64, 128x256 K64, 128x512 K128,
  256x512 K128 (multi-tile), and 128x256 K128 with `inv` + `residual`.
- Max errors 6.1e-5 / 6.1e-5 / 1.2e-4 / 1.8e-4 / 1.2e-4; 64-word OOB sentinel intact in every case.
- Conclusion: the Q8_0 dense INT8 path is correct for single-tile, multi-token, multi-tile,
  K128 and the inv/residual epilogue on real hardware. The 512+ token blocker is not in this path.

## Coverage Gap / Open (do not read as a Q4_K/Q5_K pass)
- The shipped harness covers Q8_0 only. `Q4_K`/`Q5_K` asymmetric weights — the likely dense
  format and the remaining epilogue branch — are **not** covered by the shipped cases.
- A synthetic Q4_K packer + intended-value reference was prototyped locally: uniform factors and
  single-block/per-k variants pass, but randomized per-block/per-k factors mismatch on the GPU
  while the packer round-trip passes. The cause was not isolated (synthetic packer layout vs.
  shader unpack) and the cases were not shipped as passing tests. Before any Q4_K/Q5_K claim,
  re-run with the validated model's real Q4_K/Q5_K weights or a packer validated against an
  independent decoder, and require `greedy_exact_match: true` / `max_q8_diff = 0`.
- Dense INT8 stays unenabled; no beta gate is closed by this harness.

## Local Agent GPU Command
```bash
bash diagnostics/p8k-dense-int8-equivalence.sh
```