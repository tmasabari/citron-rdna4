# PR #23 — Native INT8 WMMA: toolchain blocker resolved, GPU execution blocked (environment)

Date: 2026-12-19
Target: RX 9070 (RADV GFX1201), Vulkan device 0x7550, Mesa/RADV 26.2.4
Toolchain: shaderc/glslc 2026.1-1 (glslang 16.1.0), glslangValidator 16.2.0, SPIRV-Tools 2026.1

## Step 1 — Diagnostic + evidence preserved
`diagnostics/int8-wmma-probe/`: `int8-wmma.comp` (minimal 16x16x16 int8 coop-mat, int32 acc,
valid production pattern: acc init `(0)`, operands loaded, `coopMatMulAdd`, `coopMatStore`),
plus element-access variant (`int8-wmma-ea.comp`), load-into-accumulator variant
(`int8-wmma-loadinto2.comp`), production `-O` SPIR-V (`int8-O.spv` + `.asm` disassembly),
and element-accumulator SPIR-V. All compile+validate.

## Step 2 — Production optimization flags: PASS (with `--target-env=vulkan1.3`)
- `glslc -O --target-env=vulkan1.3 int8-wmma.comp` → compiles, `spirv-val` OK, all coop-mat ops
  (2 Load, 1 MulAdd, 1 Store, 3 Type).
- **User's exact diagnostic (no -O, `--target-env=vulkan1.3`) re-run and confirmed**: both
  shaderc/glslc 16.1 and glslangValidator 16.2 COMPILE OK, both `spirv-val` OK, producing
  IDENTICAL coop-mat SPIR-V: `OpTypeCooperativeMatrixKHR` int8/UseA, int8/UseB, int32/Accumulator;
  `OpCooperativeMatrixLoadKHR` x2; `OpCooperativeMatrixMulAddKHR` with ALL FOUR signed flags
  (`MatrixASignedComponentsKHR|MatrixBSignedComponentsKHR|MatrixCSignedComponentsKHR|
  MatrixResultSignedComponentsKHR`); `OpCooperativeMatrixStoreKHR`. Signed `OpTypeInt 8 1` and
  `OpTypeInt 32 1` confirmed. So the minimal native INT8 WMMA compiles+validates on both compilers.
- NOTE: `glslc -O` WITHOUT `--target-env=vulkan1.3` FAILS with
  `SPV_KHR_vulkan_memory_model extension requires SPIR-V version 1.3 or later` — the optimizer
  emits the Vulkan memory-model extension but the default target SPIR-V version is too low.
  This is a target-env/SPIR-V-version requirement, NOT an int-accumulator limitation.
- glslangValidator is a front-end (no `-O`); optimize via `spirv-opt`.

## Step 3 — GPU execution + INT32: BLOCKED (environment, not int8, not toolchain)
Re-tested with the production `-O` SPIR-V (`int8-O.spv`): `vkCreateComputePipelines` **crashes
RADV in a fresh process** (exit 139, BEFORE_PIPE printed, same address as minimal trivial
non-coop-mat). This is the same environment pipeline-creation crash as before — NOT int8-specific
and NOT the toolchain. The harness cannot execute the kernel, so INT32 correctness is NOT verified.
(No fabrication of results.)

## Step 4 — Native WMMA lowering via RADV/ACO: BLOCKED (environment)
Requires a working pipeline to run ACO/ISA diagnostics; pipeline creation crashes. SPIR-V has
the coop-mat ops, but ISA lowering cannot be confirmed without execution.

## Step 5 — Original Citron-specific defect: FALSE PREMISE / misattribution (disproven)
The routed shader (`shaders/qwen4_routed_int8.comp`) claims glslang rejects int-accumulator
`coopMatStore`/element access. **Disproven** — all of the following compile+validate with
`glslc -O --target-env=vulkan1.3`:
- `coopMatStore` on int accumulator (diagnostic int8-wmma.comp)
- element access `c[0]` on int accumulator (int8-wmma-ea.comp)
- `coopMatLoad` INTO int accumulator (int8-wmma-loadinto2.comp, proper operands)
The original failure was most likely the glslc `-O`-without-`--target-env=vulkan1.3`
SPIR-V-version/target-env issue (step 2 note), misattributed to an int-accumulator limitation.
There is NO toolchain/limitation blocking native INT8 WMMA; the DP4A path was a false-premise
workaround.

## Steps 6–10: core SCAFFOLD + integration + static/unit + docs
The full production WMMA routed prefill (packed IQ3 reconstruction, blockwise scaling, adaptive
expert geometry, compact operand staging, approved optimizations) and GPU correctness/performance
validation are **pending/blocked by the environment pipeline-creation crash** (steps 3/4).
`diagnostics/p8k-int8-wmma-prefill.comp` is a CORE SCAFFOLD (static-compiles; not a complete
validated production kernel). GPU validation is blocked; the full production kernel is pending
the environment fix.

## NOT claimed
- Int8 WMMA not validated on GPU (execution blocked environmentally).
- Int8 WMMA not shown broken (all int-accumulator ops compile+validate; defect = false premise).
- P8K complete not claimed (no DP4A substitution; full production kernel + GPU validation pending environment fix).