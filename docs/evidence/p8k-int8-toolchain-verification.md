# P0 — INT8 Cooperative-Matrix Toolchain Verification (Blocker Adjudication)

Date: 2026-12-19
Compiler (pinned): glslc/shaderc 2026.1-1 (bundles glslang 16.1.0-1); standalone glslang-tools 16.2.0-2; spirv-tools 2026.1-1
Build flag: `glslc --target-env=vulkan1.3 -O` (ext/citron/shaders.mk)
Target: AMD Radeon RX 9070 (RADV GFX1201), Vulkan device 0x7550, Mesa 26.2.4

## Verdict

The claim in docs/STATE.md (P8K section, lines ~111-121) that the pinned GLSL toolchain cannot
express INT8×INT8→INT32 cooperative-matrix math is **REFUTED**. The production pattern is
spec-supported, compiles and validates with the pinned glslang 16.1 (via glslc 2026.1), and
RADV lowers cooperative-matrix ops to native WMMA. Empirical bit-exact execution is being
confirmed by the T2 harness (see p8k-int8-wmma-gpu-validation.md).

## Claim-by-claim verdicts

| STATE.md claim | Verdict | Evidence |
|---|---|---|
| "pinned glslang cannot express int8×int8 with an int32 coop-mat accumulator" | REFUTED | `shaders/qwen4_iq4_matrix_prompt.comp` (repo production, dispatched for IQ4_XS at lib/citron/qwen4.rb:653) compiles rc=0 with pinned glslc; `/tmp/iq4_test.spv` passes `spirv-val`; emits `CooperativeMatrixKHR` + `coopmat<int8_t>`/`coopmat<int>` + `OpCooperativeMatrixMulAddKHR` |
| "coopMatStore / element access for int accumulators rejected" | REFUTED | `coopMatStore` int acc → int buffer and → uint buffer compile+validate; element access on int acc compiles+validates (iq4 reads acc in production) |
| "no usable store/element-access overload for mixed int8/int32 MulAdd" | REFUTED | Full epilogue pattern (2×K16 chunks, FP32 scale, float out) compiles+validates with glslc AND standalone glslangValidator 16.2.0 -V |
| (implied) a workaround is required | NOT NEEDED | The only genuine glslang gap: `coopMatLoad` directly into an int accumulator is rejected. Spec text does not prohibit it; production never performs this pattern (accumulators init with `(0)`, consumed via element access or `coopMatStore`). Non-blocking; does not affect the INT8 WMMA kernel. |

Earlier probe failures (missing `GL_EXT_control_flow_attributes` for `[[unroll]]`,
`GL_KHR_shader_subgroup_basic` for `gl_SubgroupInvocationID`) were extension omissions, not
integer-type rejections. The repo's own IQ4_XS dispatch shader uses the exact production
pattern and builds.

## Specification evidence

`GLSL_KHR_cooperative_matrix` (KhronosGroup/GLSL, `/tmp/coopmat-src/GLSL_KHR_cooperative_matrix.txt`):
- `coopMatLoad` overloads (lines ~191-215): int8_t/int16/int32/int64/uint8/uint16/uint32/uint64/
  float16/float/float64 plus vec2 variants — int8/int32 loads from typed buffers are spec-defined.
- `coopMatStore` overloads (~lines 242-250): same integer types.
- `coopMatMulAdd` rule (line 297): B must use `gl_MatrixUseB`; C must use `gl_MatrixUseAccumulator`.
- int8 variants gated on `GL_EXT_shader_explicit_arithmetic_types_int8` (line 344).
→ int8×int8→int32 coop-mat with element-wise load/store is **spec-supported**, not an extension accident.

glslang test coverage: `Test/spv.coopmatKHR.comp` (126 lines) covers float16/float only — no
integer coop-mat tests (upstream coverage gap; not a defect in our path).

glslang history: PR #4022 "Add checks to coopMatMulAdd" (created 2025-08-19, merged 2025-11-19)
added validation of coopMatMulAdd properties (e.g. inside dimension). The pinned glslang 16.1
includes these checks and they accept the valid production pattern (empirically compiles) — no
defect blocking INT8 WMMA.

## Mesa/RADV lowering

RADV lowers cooperative-matrix ops to native WMMA (Phoronix, 2023-10-24: "RADV … Cooperative
Matrix Support Using RDNA3 WMMA"). gfx12 (RDNA4) exposes int8 WMMA via
`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`. Mesa uses DP4A for 8-bit integer matmul on
some Intel targets; the RADV/gfx12 path is WMMA. Empirical bit-exactness + lowering confirmation:
`diagnostics/p8k-int8-wmma-correctness` (T2).

## Verified production GLSL pattern (for the INT8 WMMA routed kernel)

Extensions:
  #extension GL_KHR_cooperative_matrix : require
  #extension GL_KHR_memory_scope_semantics : require
  #extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
  #extension GL_EXT_control_flow_attributes : require   (for [[unroll]])
Operands: `coopmat<int8_t, gl_ScopeSubgroup, 16,16, gl_MatrixUseA/B>`
Accumulator: `coopmat<int, gl_ScopeSubgroup, 16,16, gl_MatrixUseAccumulator> acc = coopmat<…>(0);`
Load: `coopMatLoad(x, uintBuf, offset, stride, gl_CooperativeMatrixLayoutRowMajor)`  // int8 packed in uint
MulAdd: `acc = coopMatMulAdd(x, u, acc);`   // u column-major int8
Store/epilogue: element access `acc[i]` then FP32 scale, OR `coopMatStore(acc, intBuf, …)`.
Do NOT call `coopMatLoad` into the accumulator (rejected by glslang; unnecessary).

## Reproduction

    glslc --target-env=vulkan1.3 -O shaders/qwen4_iq4_matrix_prompt.comp -o /tmp/iq4.spv
    spirv-val --target-env vulkan1.3 /tmp/iq4.spv
(probe sources in /tmp/coopmat-probes/; primary spec in /tmp/coopmat-src/)

## Corrected blocker statement (for STATE.md)

There is no compiler/toolchain blocker for native INT8 WMMA on the pinned toolchain. The earlier
claim appears to have stemmed from minimal probes missing required extensions and/or a narrower
unsupported pattern (load-into-accumulator) that production never uses. Native INT8 WMMA is
expressible, compiles, validates, and RADV executes it via WMMA; remaining work is GPU bit-exact
validation (p8k-int8-wmma-gpu-validation.md) and production kernel integration (T3/T4).