# P8K-INT8 — Reviewed implementation plan

**Status:** Approved scope; implementation pending. **Delivery:** one integrated development patch and consolidated local validation. **Companion:** `P8K_INT8_CONTEXT.md` (historical evidence and source references). This plan supersedes conflicting proposals in that context. Use current main and repository policies as source of truth.

## 1. Mission and boundaries

Implement native Vulkan signed INT8 prefill on RX 9070 gfx1201 for Qwen4-35B-A3B GSQ-RCO IQ3_XXS with existing PLE shard. Target 8,000 actual cold prompt tokens/s on representative 8K–16K prompts. Historical 3,903.05 t/s PF08 result is not a matched baseline; capture current FP16 baseline first. 5,000 and 6,500 t/s are evaluation milestones, not guarantees. Preserve FP16 default, DFlash2, decode, existing 128K-configured usage, experimental 256K placement, memory guards, recovery and GGUF format. No HIP, FP8, INT4, mandatory conversion, approximate prompt compression or new production dependencies. No intermediate user approvals or prototype deliveries. Internal tests and debugging are permitted and required; deliver one patch after integrated work.

## 2. Evidence and design review

- User-run Vulkan probe confirms 16×16×16 signed INT8 A/B, signed INT32 C/result, subgroup scope, non-saturating tuple. Device AMD RX 9070 RADV gfx1201; wave32/64 available. Feature exposure is not proof of compiler support or native ISA execution. Do not repeat general capability investigation; integrate feature checks in production runtime.
- Previously inspected main f89ff52d1914c75dd6bf22708110cd3b3fde71ca: routed shader uses four wave32 subgroups, 128 threads, 64 output rows and up to 64 jobs, K32/K64 staging, FP16 operands and FP32 accumulation. K64 default; K32 optional. Three shared operand arrays total 27 KiB or 15 KiB, excluding jobs. INT8 savings depend on scale storage and padding.
- Existing fused gate/up, SwiGLU, Q8 packing and inactive WMMA panel skipping must be reused. Direct FP16 loading still reads LDS. INT8 fragment layout is not established by FP16 layout.
- Lucebox source f31770f9469fdb29fe3a83cdc0f053f134ed782e demonstrates packed IQ3 reconstruction and native gfx12 integer WMMA. Its adaptive MIX kernel is FP16 for ROCmFP2/FP3, not proof of IQ3 INT8 scheduling performance. Strata tuning is historical combined evidence, not isolated flag attribution; Radiance source unverified. Respect licenses; transfer concepts, not incompatible HIP code.
- Previous portable arithmetic examples are correct (0.75 and 2.09375); strengthen with independent randomized and real-block oracles. No defect established in those constants.
- Key risks: exact integer representation, per-output scaling, fragment layout, shader compiler/runtime feature enablement, scale overhead, descriptor ABI, synchronization, quality drift and memory pressure. Prioritize these over speculative scheduler redesign.

## 3. Ranked scope and implementation contract

| Rank | Work package | Mandatory outcome |
|---|---|---|
| 0 | Baseline and source audit | Time-boxed matched FP16 measurement; trace all build, feature, dispatch, descriptor and output sites |
| 1 | Native INT8 math and packed reconstruction | Production routed gate/up and down paths for compatible IQ3/Q8; exact representation or fallback |
| 2 | Blockwise scaling | Correct FP32 accumulation per compatible scale group; no extra global scaling pass |
| 3 | Compact operands | Packed INT8 staging, scale reuse, uniform barriers, inactive work reduction |
| 4 | Runtime integration | Feature-gated pipeline, format/shape compatibility, observable dispatch and FP16 fallback |
| 5 | Adaptive MoE | Preserve 64-route ABI initially; add useful small/large variants with coordinated descriptors and dispatch |
| 6 | Fusion and batch | Preserve fused epilogue; select best safe K staging and physical batch |
| 7 | Validation and packaging | Portable tests, GPU correctness, matched performance, regression, docs and one patch |

Conditional within same delivery: direct register fragment loading, double buffering, persistent scheduling, dense/backbone INT8, workspace reuse and further fusion only if measured cost warrants complexity. Do not require all possible tile widths or experimental variants to ship. FP8 and KV rotation deferred. Preserve canonical P8K task IDs in existing tracking; this ranking is a work-package ordering, not a renumbering.

## 4. Existing implementation versus required change

| Existing | Required INT8 change |
|---|---|
| `weight_pair`, `scaled_bytes` expand signed codes to FP16 | Reconstruct exact packed integer codes; keep scales separate |
| Q8 block: float scale, eight packed words, sum | Reuse packed activation words; preserve sum where required |
| FP16 WMMA with FP32 accumulation | INT8 WMMA with bounded INT32 partials, FP32 scaled accumulation |
| K32/K64 staging | Compact INT8 staging; choose scale-compatible K16/K32 groups independently of staging depth |
| FP16 direct fragment mapping | Standard cooperative loads first within integrated implementation; direct INT8 mapping only when verified |
| 64-job descriptor, high 8 bits count, low 24 bits offset | Preserve ABI or change producer, consumer, allocation and dispatch together; validate count/offset bounds |
| Existing inactive panel skip | Skip unused reconstruction/loads where safe; all workgroup barriers uniform |
| Fused gate/up and Q8 output | Reuse epilogue, rounding, clustered reductions, output indexing |
| Down writes FP32 | Preserve FP32 output and routing semantics |
| `PrefillPolicy.wmma_variants` | Extend selection without breaking existing direct/stream/K32 options or callers |
| Multiple quant formats | Explicit per-operation compatibility; fallback for unsupported affine/subscale formats |
| Existing decode and context machinery | No unrelated changes; preserve committed tails, checkpoint and draft windows |

## 5. Mathematical design

For each output token t and weight row r, partition K into groups g where both scales are constant. Compute `P[t,r,g] = sum(qx[t,k] * qw[r,k])` in INT32, then `Y[t,r] += float(P[t,r,g]) * sx[t,g] * sw[r,g]` in FP32. Scale boundaries are the intersection of weight and activation scale boundaries, not necessarily the staging depth. A K16 matrix operation may require masking/splitting if a scale changes inside it. Never merge differently scaled partials before applying scales. A 32-element signed INT8 dot is bounded by 524288 in magnitude; prove actual accumulation bounds for each format. Use non-saturating accumulation.

### Representation contract

Inspect actual `tile_dot.glsl`, grid tables, signs, metadata and GSQ-RCO format. For IQ3_XXS existing scale is `block.d * block.factors.x * 0.5`; confirm exact reconstruction and any special format flags. Establish that each signed code fits [-128,127] or that an exact integer rescaling exists with compensating scale. No clipping, wraparound or lossy requantization disguised as equivalent math. If exact mapping cannot be established, fall back and report coverage. Affine formats require correction terms and are outside initial mandatory IQ3 scope. Q8 signed unpacking must preserve -128 if valid in source format. Use real model blocks in tests.

### GPU implementation

Use `coopmat<int8_t,...>` A/B and `coopmat<int,...>` accumulator with compiler-supported GLSL extensions and SPIR-V capabilities. Query and enable required features on selected physical device; require compute-stage subgroup size control and supported wave32 pipeline. Check workgroup limits, shared memory and alignment. Start from existing routed kernel structure; use packed LDS and separate scales, apply scaling to each accumulator element with correct token/row mapping. Reuse scale products where possible; avoid extra global intermediate tensors. Do not assume INT32 fragment ownership equals FP32 ownership. Validate native load layout, stride units and orientation. Use standard cooperative load as safe implementation; direct mapping is conditional optimization. Preserve synchronization and buffer bounds. Inspect generated ISA if available; SPIR-V alone does not prove native lowering.

## 6. Scheduling and runtime policy

Route tile width is independent of K staging. Existing 64-route tile is baseline; consider 16/32 for sparse experts and 128 only if weight reuse offsets pressure. Do not hardcode unmeasured thresholds as optimal. Use actual route counts and GPU-generated descriptors; avoid new CPU readback or synchronization. If multiple variants require separate dispatches, account for launch cost and descriptor partitioning; no job duplication or omission. Validate zero routes, tails, repeated token routes, maximum offset/count and workgroup limits. Skip inactive panels without divergent barriers. Retain existing batch/tail/checkpoint constraints including PF08 mode26 guards.

Proposed environment contract (adapt to repository naming):

- `CITRON_RDNA4_PREFILL_MATH=fp16` default: identical existing path.
- `...=int8`: require device/pipeline support, fail initialization with actionable message if absent. Eligible operations must execute INT8; incompatible operations may fall back only with explicit reason counters. Zero eligible dispatches on target workload is a validation failure.
- `...=auto`: select only validated supported variants; otherwise FP16. Until performance and quality gates pass, auto may conservatively retain FP16.
- `CITRON_RDNA4_EXPERT_TILE=auto` or supported fixed width: reject unsupported combinations, never silently reinterpret. Keep route width distinct from existing routed K32/K64 option.

No recovery by retrying a partially executed stateful dispatch on FP16. Fallback decisions occur before submission; device loss follows existing recovery path. Record selected precision, geometry, eligible/executed/fallback counts and reasons without per-token logging overhead.

## 7. Source integration map

Reopen current main, record HEAD and dirty state. Inspect `shaders/qwen4_routed_wmma.comp`, `tile_dot.glsl`, `qwen4_matrix_operands.glsl`, `qwen4_fragments.glsl`, `qwen4_matrix_half.glsl`, dense/backbone shaders; `lib/citron/prefill_policy.rb`, `graph_prefill.rb`, `committed_prefill.rb`, `long_context_prefill.rb`. Discover native device creation, shader build/registration, pipeline specialization, route descriptor producer, workspace allocation and dispatch sites using repository search. Do not assume guessed paths exist. Reuse diagnostics `bench-qwen4-expert-prefill`, `check-rdna4-prefill`, `rx9070-matrix.rb` where present. Prefer one routed INT8 shader and shared helpers only when useful; extend existing tests and diagnostics. Earlier capability/probe patches may be present: inspect and reuse or supersede without duplicate files. Do not treat primitive probe as production implementation.

## 8. Unit testing and validation options

Use existing Ruby Minitest for portable policy, descriptor and arithmetic tests; existing native C/C++ harness for runtime/layout checks; GLSL compiler and spirv-val for shader checks; lightweight GPU harness for actual matrix correctness. No mandatory PyTorch or new test framework. Seed randomized tests and report failing seed. Independent reference must not call production reconstruction helper for expected values. Test actual GGUF blocks sampled across layers and experts without embedding model weights in public patch.

| Test family | Required cases | Oracle |
|---|---|---|
| Quantization | Grid extrema, signs, metadata, zero scales, Q8 boundaries, real IQ3 blocks, unsupported formats | Exact signed codes and correct scales vs independent format decoder |
| Matrix | Zero, identity, asymmetric matrices, signed extremes, random tiles, K16/K32/K64, orientation | Exact integer partials vs int64 CPU reference |
| Scaling | Different token/row/block scales, mixed boundaries, cancellation, zero and large/small finite scales | FP64 reference and documented FP32 error bounds |
| Fragment mapping | Unique per-element values, row/column orientation, all lanes, partial tiles | Exact output coordinate mapping |
| Fusion | Gate/up, SwiGLU, zero scale, rounding ties, Q8 pack/sum, down output | Independent float reference; bounded error and valid quantization |
| Routing | 0,1,15,16,17,31,32,33,63,64,65,127,128,129; skewed experts, repeated routes, capacity | Every job exactly once, correct expert and output slot |
| Dispatch | Default, explicit INT8, auto, missing feature, invalid config, unsupported format, pipeline failure | Defined policy and reason counters |
| Memory | Allocation limits, partial tiles, guard rejection, canaries where practical | No OOB, overflow, leaks or guard bypass |
| Integration | Ordinary/DFlash2 prefill, tails, cache reuse, cancellation, JSON/UTF8/stop/tool | Existing functional contracts |

Portable reference example (Ruby):

```ruby
require 'minitest/autorun'
class Int8MathTest < Minitest::Test
  def dot(w, x, sw, sx)
    w.zip(x).sum { |a,b| a*b } * sw * sx
  end
  def test_scale_boundaries
    assert_in_delta 2.09375,
      dot([1,2],[3,4],0.5,0.25) + dot([2,3],[4,5],0.25,0.125), 1e-6
  end
  def test_signed_bound
    assert_equal 524288, dot(Array.new(32,-128),Array.new(32,-128),1,1)
  end
end
```

This is a mathematical oracle example, not a test of production GPU code. Validate shader compilation using actual repository target flags, SPIR-V capabilities and validation environment. Run GPU harness with actual INT8 pipeline and check output readback; verify shader selection and ISA where tooling permits. Exact integer reconstruction/dot/route mapping required. FP32 tolerances must be fixed before evaluating candidate quality using representative data, absolute + relative error with near-zero handling, finite checks and worst-case reporting. FP16 baseline rounds operands, so bitwise equality across precisions is not generally expected. Compare logits, representative perplexity or task quality, greedy behavior and DFlash2 acceptance; document dataset, seeds, thresholds and results. Do not silently relax thresholds after failure.

## 9. Consolidated performance protocol

Capture matched FP16 baseline on current main and same model hashes, PLE, prompt tokens, batch, context, KV placement, delta mode, DFlash2 settings, output length, sampling and device. Record driver, clocks/thermal conditions, commit and command. Cold means no reusable prompt prefix; warm shader/pipeline setup may be measured separately. Report actual processed tokens, GPU prefill time, wall time and TTFT separately. Use representative natural language/code/agent prompts, not only repetitive synthetic prompts.

1. Time-box baseline profiling: per-shader costs and INT8 eligible share; identify Amdahl limit. No prolonged CPU/GPU tensor comparison.
2. After integrated implementation, screen FP16 vs INT8 fixed64 vs INT8 adaptive and compact/direct variants at 8K/16K, batch 4096 initially. Use short screening runs, discard unsafe/slower variants.
3. Screen batch 512/1024/2048/4096/8192 subject to memory guard; avoid exhaustive Cartesian product. Compare K32/K64 and only useful route variants.
4. Repeat finalists at least three times; report median, range and individual results. Alternate baseline/candidate where practical to reduce thermal bias.
5. Validate 4K/8K/16K/32K/64K and near usable 128K prompt with output headroom. Preserve existing experimental near-256K host-backed placement separately; do not claim dynamic KV streaming certification.
6. Run matched decode and DFlash2 tests, representative agent workload, focused soak and memory rejection/recovery. Extend soak only if risk or evidence warrants.

Metrics: actual prefill t/s, TTFT, decode t/s, acceptance, shader time, INT8 coverage, fallback reasons, LDS/VGPR/spills and ISA when available, VRAM/GTT/RSS, memory guard results, failures/cancellations. Record unsupported profiling metrics rather than invent them. Use measured costs to prioritize optimization. Amdahl formula `speedup=1/((1-f)+f/s)`; 80% accelerated 2x yields 1.67x, below target. Do not use assumed effort percentages as measured runtime shares.

## 10. Acceptance and decision rules

- Mandatory correctness, safety and regression gates pass before recommending INT8. Preserve stable FP16 default and behavior.
- Native INT8 dispatch verified on eligible target projections; no silent fallback masquerading as acceleration.
- Target 8000 actual cold prompt t/s on representative 8K–16K; report best measured result even if target missed. 5000/6500 milestones do not override correctness. If slower than matched FP16, keep experimental or remove ineffective path; do not enable auto by default.
- Decode regression initial budget 2% relative to matched baseline, account for measurement variability; investigate repeatable degradation. Quality thresholds fixed before final comparison. No material model quality loss or DFlash2 degradation.
- Preserve 128K-configured usage, existing experimental 256K behavior, memory guards, controlled rejection, fresh-process recovery and API contracts. No new device loss or uncontrolled memory growth.
- No requirement to implement every conditional optimization if target is achieved safely. If target missed, report measured bottleneck and remaining opportunities, not speculative success.

## 11. Delivery and privacy

One integrated `p8k-int8-full-implementation.patch` relative to recorded main, with shader/runtime/scheduling/test/docs changes. Include new files in diff; exclude generated binaries, model data, private logs and unrelated changes. Run git diff --check and verify apply on clean baseline or equivalent staging worktree. Follow AGENTS.md and privacy rules; no personal email, absolute personal paths, credentials or direct main commits. Use noreply identity if authorized to commit. Provide one consolidated validation entry point using existing infrastructure, machine-readable benchmark results, validation report, updated benchmark/status docs and PR description. Report exact commands, pass/fail/skipped tests, limitations, measured performance and rollback instructions (FP16 default). Do not mark unexecuted GPU tests as passed.

## 12. Autonomous execution instruction

Read this plan, companion context and repository policies. Complete all mandatory work packages in one integrated development change. Internal implementation/test dependencies are not approval gates. Fix defects, optimize using measured Pareto bottlenecks, validate locally on physical RX 9070 and package once. FP8 is deferred. Preserve model format, existing architecture, decode and safety. Do not stop for intermediate approvals; report genuine blockers and incomplete gates at final delivery. No further general hardware capability research is needed.

## Review limitations

This is a reviewed design specification, not a source patch or GPU test result. Source evidence is from prior inspected revisions and the supplied context; current main must be checked locally. Proposed runtime names, geometry candidates, thresholds and benchmark protocol are engineering choices, not measured optimal settings. Exact IQ3 representability, INT8 fragment mapping, shader compilation and actual performance remain implementation validation requirements.
