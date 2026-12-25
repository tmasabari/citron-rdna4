# Dense INT8 512+ Token Blocker — Verified Findings & GPU Validation Playbook (2026-12-25)

## Verified Physical RX 9070 Status
- **`Q8_0` dense INT8 GPU equivalence (`diagnostics/p8k-dense-int8-equivalence.sh`): 5/5 PASS** on RX 9070 (`gfx1201`, Mesa RADV 26.2.4) across single/multi-tile (`128x128`, `128x256`, `128x512`, `256x512`), `K128`, `inv + residual`, and 64-word OOB sentinels (`max_err` `6.1e-5`..`1.8e-4`).
- **`IQ4_XS` (`compact_dot.glsl`) confirmed NOT defective:** `IQ4_XS` is `d`-only in `compact_dot.glsl` (its `block.d` already folds the subblock scale), so line 78 of `shaders/qwen4_dense_int8_coop.comp` (`vec2(quant.d, 0.0)`) is correct.
- **512+ token blocker is NOT isolated to the `Q4_K`/`Q5_K` asymmetric path:** the v6 symmetric-only A/B (dense `Q8_0` + `IQ4_XS`, routed INT8 off) still fails 8K/16K exact-match against FP16 and the runner exits 1. The all-dense + routed-INT8 `!` run is confounded by routed INT8; v4 dense-only all-dense failed with `!` repeated, while dense-only symmetric fails with different incoherent output. Dense INT8 remains disabled by default (FP16 stays production default).

## Live A/B Result — 2026-12-25 (FAIL, blocker not isolated)

Command (dense-only symmetric, routed INT8 off):

```bash
MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
RUN_DENSE_EQUIV=1 RUN_SPILL_CHECK=1 \
RUN_DENSE_INT8=1 DENSE_SYMMETRIC_ONLY=1 RUN_ROUTED_INT8=0 \
REPS=3 bash diagnostics/p8k-rx9070-validate.sh
```

Observed: primitive 9/9, routed coop equivalence 24/24, dense `Q8_0` equivalence 5/5, spill audit 4/4; but `long_context_exact_match=false` at 8K/16K and the runner exits 1. The symmetric-only dense path therefore still fails at 512+ tokens, so the v6 recommendation to use this A/B as proof that `Q4_K`/`Q5_K` is 100% of the blocker is not supported. The runner now stores 8K/16K text and fails the dense A/B on exact-match mismatch; a residual dense symmetric defect remains open.

## Immediate GPU Model Isolation & Step 4 Spill Audit
1. **Run Step 4 zero-VGPR/SGPR-spill audit + dense `Q8_0` equivalence (no model needed):**
   ```bash
   RUN_DENSE_EQUIV=1 RUN_SPILL_CHECK=1 bash diagnostics/p8k-rx9070-validate.sh
   ```
2. **A/B isolate symmetric-only dense INT8 (`Q8_0` + `IQ4_XS`) on the live 35B GGUF server** (routed INT8 off so the dense path is not confounded; this is expected to fail until the dense blocker is fixed):
   ```bash
   MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
   RUN_DENSE_EQUIV=1 RUN_SPILL_CHECK=1 \
   RUN_DENSE_INT8=1 DENSE_SYMMETRIC_ONLY=1 RUN_ROUTED_INT8=0 \
   REPS=3 bash diagnostics/p8k-rx9070-validate.sh
   ```

## Host-Side Verification Completed
- GCC C11 static analysis (`-Wall -Wextra -Werror -Wpedantic -Wshadow -Wconversion -fanalyzer`): **PASS**
- AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined` + `--self-test-host`): **PASS**
- `bash -n diagnostics/p8k-pipeline-spill-audit.sh`: **PASS**
- Ruby Minitest (`CITRON_RDNA4_PREFILL_INT8_DENSE_SYMMETRIC_ONLY` gate): **PASS**
- Step 4 spill audit on RX 9070: **4/4 shaders PASS** (routed/dense INT8 coop and routed/dense wmma), zero spills/scratch; host self-test treats unavailable executable-property queries as FAIL (fail-closed).
- `FLOAT64` statistic conversion in `src/vulkan/pipeline_spill_check.c` hardened against non-finite/out-of-range casts; ASan/UBSan clean.

## Remaining Local-Agent Wiring & Cleanup
- `ext/citron/CMakeLists.txt` & `ext/citron/bindings.c`: wire `src/vulkan/timestamp_profiler.c`, `src/draft/suffix_dflash2.c`, and `src/vulkan/pipeline_spill_check.c` into `citron_native` and hook `lib/citron/dflash2.rb` (preserving `--dflash2-width 8 --dflash2-confidence 0.35 --no-dflash2-adaptive`).
- Drop untracked/stale artifacts before PR #23 merge: `comp.spv`, `p8k-vulkan-capabilities.txt`, `p8k-int8-full-implementation.patch`, `full.diff`, and `codeonly.diff`.
