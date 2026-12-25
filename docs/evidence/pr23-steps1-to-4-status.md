# PR #23 (`INT8_decode`) — Steps 1–4 Implementation & Pre-GPU Validation Status

- **Target Hardware:** AMD Radeon RX 9070 (non-XT, `gfx1201`, 56 CU, 16 GB VRAM, 245 W cap), Mesa RADV Vulkan.
- **Target Model:** Qwen4-35B-A3B `GSQ-RCO-IQ3_XXS` (100% VRAM-resident GGUF).
- **Production Default:** FP16 remains the default until all physical RX 9070 validation gates pass.

## Summary of Changes

1. **Step 1 — 16K Vulkan Timestamp Profiler:**
   - `src/vulkan/timestamp_profiler.{h,c}` (present on branch) + `diagnostics/scripts/summarize_timestamps.py` stage breakdown across `dense_qkv_o`, `shared_experts`, `routed_gate_up`, `routed_down_proj`, `deltanet_30L`, `flash_attn_10L`, and `host_submit_barrier`.
2. **Step 2 — Phase 2 Dense INT8 Prefill Fix & Policy Alignment:**
   - Fixed out-of-bounds LDS indexing in `shaders/qwen4_dense_int8_coop.comp` (`ascale[(tid%2)*TILE+token+r]` and `act_sum[(tid%2)*TILE+token+r]` -> `[(tid%2)*TILE+r]`), preventing LDS corruption on all `token > 0` workgroups.
   - Aligned `src/prefill_policy.{h,c}` with PR #23 environment gates (`CITRON_RDNA4_PREFILL_MATH`, `CITRON_RDNA4_PREFILL_INT8_VALIDATED`, `CITRON_RDNA4_PREFILL_INT8_DENSE_VALIDATED`, `CITRON_RDNA4_PREFILL_INT8_CAPABLE`, `CITRON_RDNA4_PREFILL_INT8_BACKEND`) and all 5 compact GSQ-RCO/Swift routed formats (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`).
3. **Step 3 — Hybrid CPU Suffix-Tree + DFlash2 Drafting:**
   - Implemented $O(1)$ ring-buffer append (65,536-token window, zero `memmove`) and 2-gram hash-indexed suffix proposal (`CITRON_SUFFIX_MAX_PROBES=64`) in `src/draft/suffix_dflash2.{h,c}`.
   - Fixed stochastic speculative verification to sample the exact residual distribution $\text{norm}(\max(0, p - q))$ on rejection, preserving unbiased sampling and `greedy_exact_match: true`.
   - Extended fallback telemetry counters (`suffix_hits`, `suffix_fallbacks`, `dflash2_fallbacks`, `kv_cache_fallbacks`, `decode_fallbacks`).
4. **Step 4 — Vulkan Zero-VGPR-Spill Gate:**
   - Fixed `src/vulkan/pipeline_spill_check.{h,c}` to match Mesa RADV/ACO `VK_KHR_pipeline_executable_properties` statistic names (`"Spilled VGPRs"`, `"Spilled SGPRs"`, `"Scratch size"`, `"LDS size"`) with `VkPipelineExecutableStatisticFormatKHR`-safe value decoding.

## Host-Side Verification Completed

- GCC C11 static analysis (`-Wall -Wextra -Werror -Wpedantic -Wshadow -Wconversion -fanalyzer`): **PASS**
- AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`): **PASS**
- C unit tests (`test/unit_steps2_to_4.c` — policy, 70K-token ring wraparound, 60K-trial Monte Carlo rejection sampling, mock RADV/ACO spill stats): **PASS**
- Ruby geometry/LDS bounds tests (`test/prefill_int8_dense_geometry_test.rb`): **PASS**

## Pending Physical RX 9070 GPU Validation (Local Agent)

- `glslc -O --target-env=vulkan1.3 -Ishaders shaders/qwen4_dense_int8_coop.comp` + `spirv-val`
- `diagnostics/p8k-rx9070-validate.sh` for the routed coop/workspace shaders,
  primitive correctness and routed equivalence (those stages already passed in
  prior evidence). Note: this script does NOT build or run
  `shaders/qwen4_dense_int8_coop.comp`; the dense INT8 path needs a dedicated
  equivalence harness (greedy_exact_match, max_q8_diff=0, vgpr_spills=0,
  scratch_bytes=0, decode regression <= 2%, 128K health, 512 MiB VRAM guard &
  OOM recovery) before any performance or correctness claim.
- 16K prefill Vulkan timestamp capture & Phase 2 throughput measurement (target ~5,500–6,500 tok/s)

## Reviewer addendum — 2026-12-25 (v2 applied, audited, defects fixed)

Patch applied with `git apply` (the shader hunk landed at +1 offset). Working-tree
changes are uncommitted. The patch's core claims were re-checked against the tree:

- The LDS out-of-bounds write is real: `ascale`/`act_sum`/`wfac` are `2*TILE`
  (256) entries, while the old `ascale[(tid%2)*TILE+token+r]` wrote up to index
  383 for a 4-panel grid (`token` = workgroup y * TILE). The patch's fix is
  correct and sufficient; the reader (`ascale[hb*TILE+t]`) was already in bounds
  and is now covered by a regression test.
- The suffix ring/2-gram chain and the Leviathan residual sampling are
  algorithmically correct (probes: periodic 70K tokens, period-7, new-bigram
  fallback, width clamping, ring eviction). The `end_idx == 0` guard added below
  is defensive — the chain cannot emit index 0 because hash heads are always
  >= 2 — but removes a negative-index wrap if the structure is ever corrupted.

Defects found and fixed before acceptance:

1. `src/prefill_policy.c` — the dp4a branch skipped `env->device_capable`, so a
   device without native INT8 support could still be handed
   `qwen4_routed_int8`. The runtime gate is now applied before the backend
   branch; regression assertion added (old code returned the dp4a shader).
2. `src/draft/suffix_dflash2.c` — `draft_probs == NULL` was treated as q = 1.0
   in the acceptance ratio but q = 0 in the residual. NULL now means a uniform
   draft q = 1/vocab_size in both, and is documented. Regression test: with
   p = [0.5, 0.3, 0.2], V = 3 and a NULL draft, token 0 is accepted 4000/4000
   times (old code: 2986/4000), and the emitted distribution matches p.
3. `src/draft/suffix_dflash2.c` — guard against reading `tokens[-1]` (ring wrap)
   while verifying a 2-gram at ring index 0.
4. Test moved `tests/` → `test/` to match the repo's existing C test convention,
   and a reader-side LDS bounds test was added to the Ruby geometry test.

Actual verification runs:

- `gcc -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -Wshadow -Wconversion
  -fanalyzer -Isrc ... test/unit_steps2_to_4.c src/prefill_policy.c
  src/draft/suffix_dflash2.c src/vulkan/pipeline_spill_check.c` → clean (0 warnings)
- Same build with `-fsanitize=address,undefined` → clean (0 leaks, 0 UB)
- `ruby -Ilib -Itest test/prefill_int8_dense_geometry_test.rb` → 4 runs,
  16 assertions, 0 failures
- `glslc -O --target-env=vulkan1.3 -Ishaders shaders/qwen4_dense_int8_coop.comp`
  + `spirv-val` → clean (static only; see below)

Integration status and limits (important):

- The three new C modules are standalone. `ext/citron/CMakeLists.txt` compiles
  only `bindings.c compute.c weights.c vocab.c` and `src/{compute,compact,weights}.c`,
  and there are no production call sites for `citron_select_*_shader`,
  `citron_suffix_*`, or `citron_check_zero_spill`. The live prefill policy is
  `lib/citron/prefill_policy.rb` (test/prefill_policy_test.rb: 1099 assertions)
  and the live draft path is Ruby (`lib/citron/dflash2.rb`, `draft_graph.rb`).
  The C modules are portable/reference implementations exercised only by the new
  C test; wiring them into `citron_native` is a separate change and was not done,
  so no production behavior changed.
## GPU verification — dense INT8, 2026-12-25 (FAIL)

Physical RX 9070 (RADV 26.2.4, gfx1201), pinned tested GGUF pair
(sha256 `6c9edd5e…` / `419b9385…`), 32K context / 4096 batch, FP16 vs
INT8-dense with only the dense acknowledgement set. Evidence:
`build/beta-dense-20261225/`.

Dense kernel selected for Q4_K/Q8_0/IQ4_XS/Q5_K; Q6_K and routed gate/up fall
back as expected. Short prompts (5–10 tokens) are byte-identical to FP16, but
512+ token prompts return a degenerate repeated token (`"!"`×24) on the
INT8-dense server while FP16 and an INT8-no-ack control are coherent at the
same sizes. Prefill throughput was higher on INT8-dense (4005/4729 vs
3299/3681 tok/s at 8K/16K, single runs), but the outputs are not equivalent.
The dense path must not be enabled until a dedicated equivalence harness and
dispatch/workspace/grid inspection fix this. `radiance.yaml`'s `.rad` model is
Radiance-native and was not usable by Citron; the GGUF pair was used.
