# Citron-RDNA4 — P8K INT8 implementation context

## Mission and approved scope
Implement one aggressive, integrated development patch for Vulkan-native INT8 prefill on RX 9070 (gfx1201). Target 8,000 actual cold prompt tokens/s, excluding cache hits and prompt compression. Do not deliver incremental prototypes or require intermediate user approvals. Complete source changes, portable tests, static analysis, shader build checks where available, and a single consolidated local GPU validation workflow. FP8 is explicitly deferred. Preserve FP16 default/fallback, existing GGUF format, DFlash2, decode throughput, 128K configured real-world use, experimental 256K support, memory guards and recovery. No HIP or additional runtime dependencies. Follow KISS/YAGNI/DRY and aggressive Pareto. No personal email metadata; use repository privacy rules and GitHub noreply identity if committing. Prefer a single reviewable patch or PR, not direct changes to main.

## Baseline and evidence
Repository: https://github.com/tmasabari/citron-rdna4, branch main. Previously inspected main commit f89ff52d1914c75dd6bf22708110cd3b3fde71ca; recheck current HEAD before editing. Hardware Ryzen 9700X, 64 GB RAM, RX 9070 16 GB, Ubuntu, RADV 26.2.4. Model Qwen4-35B-A3B GSQ-RCO IQ3_XXS with PLE UD-Q4_K_XL shard. Beta 0.1.0-beta.1 released; preserve stable behavior.

Historical benchmarks (not matched cross-engine comparisons):
- Citron-RDNA4 ordinary 32K batch4096: 3782 prefill, 165.64 decode; 64K batch4096: 3791.8 prefill, 164.57 decode; 16K batch32: 922 prefill.
- DFlash2/PF08 22,014 prompt tokens: 3903.05 prefill, 318.12 decode; another 22K run 3881.09/321.83. Synthetic sustained decode 535.75, peak 573.72; these are not typical agent decode results.
- Hermes 128K configured, largest observed prompt 55,979, 23,751 generated tokens at 286.81 t/s, prefix reuse 67.48%. Do not call regular 128K-configured use merely research. 256K static host-backed placement experimental; dynamic active KV streaming not certified.
- Original Citron RX7900XTX 4558.2 prefill, 303.25 decode, upstream kazuho/citron pinned 1dae5ce55c21ef3165d47774005605222fc0f6f6. Different hardware/workload.
- Strata RX9070 4928.5 prefill, 200.5 decode (different KV/MTP settings). Historical combined tuning 3378→4785 prefill (+41.7%), 125→135 decode. Individual flag contributions unverified.
- Citron historical default delta/backbone128/routed64 ~1279 prefill/173 decode; wave2 backbone64/routed32 ~3300/250. Current main benchmarks supersede these older baselines.
- Milestones 4500, 5000, 6500, 8000 t/s; 8000 is 2.05x 3903.05, not a guaranteed outcome. Amdahl: 80% of runtime accelerated 2x gives only 1.67x overall; optimize reconstruction, staging and scheduling as well.

## Confirmed physical Vulkan capability (user-run P8K-01A)
```text
device=AMD Radeon RX 9070 (RADV GFX1201) index=1
KHR_matrix=1 EXT_float8=1
matrix=1 shaderInt8=1 storage8=1 subgroupControl=1
tuple_count=20
M=16 N=16 K=16 A=1000491002 B=1000491002 C=1 R=1 scope=3 saturating=0
M=16 N=16 K=16 A=1000491002 B=1000491003 C=1 R=1 scope=3 saturating=0
M=16 N=16 K=16 A=1000491003 B=1000491002 C=1 R=1 scope=3 saturating=0
M=16 N=16 K=16 A=1000491003 B=1000491003 C=1 R=1 scope=3 saturating=0
M=16 N=16 K=16 A=7 B=7 C=9 R=9 scope=3 saturating=0
M=16 N=16 K=16 A=7 B=7 C=5 R=5 scope=3 saturating=0
M=16 N=16 K=16 A=7 B=7 C=5 R=5 scope=3 saturating=1
M=16 N=16 K=16 A=7 B=3 C=9 R=9 scope=3 saturating=0
M=16 N=16 K=16 A=7 B=3 C=5 R=5 scope=3 saturating=0
M=16 N=16 K=16 A=7 B=3 C=5 R=5 scope=3 saturating=1
M=16 N=16 K=16 A=3 B=7 C=9 R=9 scope=3 saturating=0
M=16 N=16 K=16 A=3 B=7 C=5 R=5 scope=3 saturating=0
M=16 N=16 K=16 A=3 B=7 C=5 R=5 scope=3 saturating=1
M=16 N=16 K=16 A=3 B=3 C=9 R=9 scope=3 saturating=0
M=16 N=16 K=16 A=3 B=3 C=5 R=5 scope=3 saturating=0
SIGNED_INT8_INT32_SUBGROUP_TUPLE
M=16 N=16 K=16 A=3 B=3 C=5 R=5 scope=3 saturating=1
M=16 N=16 K=16 A=0 B=0 C=0 R=0 scope=3 saturating=0
M=16 N=16 K=16 A=1000141000 B=1000141000 C=1000141000 R=1000141000 scope=3 saturating=0
M=16 N=16 K=16 A=0 B=0 C=1 R=1 scope=3 saturating=0
M=16 N=16 K=16 A=1000141000 B=1000141000 C=1 R=1 scope=3 saturating=0
```
A/B=3 signed INT8, 7 UINT8; C/R=5 INT32, 9 UINT32; 0 FP16, 1 FP32; scope3 subgroup. Wave32/64 supported, default subgroup64; explicitly request wave32 and verify required subgroup size support for compute. Use signed INT8 non-saturating INT32 first. FP8 E4M3/E5M2 tuples exposed but deferred. No further general capability investigation needed. Capability exposure is not proof of shader compiler support, correct execution or native ISA lowering. Query and enable required features in actual runtime, not only diagnostic. Device index may change; select by actual device identity.

## Source-level findings: Citron
Latest inspected main files `shaders/qwen4_routed_wmma.comp`, `lib/citron/prefill_policy.rb`. Reopen full source and all call sites locally.
- Routed shader uses Vulkan GL_KHR_cooperative_matrix, local_size_x=128, 16x16 FP16 operands/FP32 accumulator, four wave32 groups, 64 output rows and up to 64 expert jobs. Descriptor n=desc>>24, offset low24 bits; expert determined from first job. jobs[64], slot_input controls token vs job/p.used. Output mapping uses fragment_row(lane,e); preserve mapping and verify INT32 accumulator layout independently.
- Default K64: K_BLOCKS=2, LDS_STRIDE=36, PAIRS_PER_THREAD=8; RDNA4_K32: 1,20,4. Three shared uint arrays of 64*stride, about 27 KiB vs 15 KiB plus jobs. K32 trades extra barriers for reduced pressure. K32 is optional, not universal.
- `weight_pair` IQ3S/IQ3XXS uses block.d*block.factors.x*(IQ3S?1:0.5) and scaled_bytes signed. IQ2 variants have per-subblock factors; Q4/Q5 affine; Q6 other scale geometry. Do not blindly route all formats to INT8.
- Q8 activation block: 10 uint words, float scale, 8 packed words, sum. Existing scaled_bytes expands weights and activations into FP16 before WMMA. Existing gate/up fusion, SwiGLU, clustered max/sum, roundEven and packed Q8 output are already optimized; preserve them. Down projection writes float output when second_format==0.
- RDNA4_STREAM_GRID uses load_grid_metadata, grid_factors, grid_octet, stage_weight_pair; reconstructs octets separately to reduce live QuantBlocks. Reuse packed integer codes rather than converting to FP16. Inspect tile_dot.glsl and exact GSQ-RCO grid tables; verify signed value range, no silent clipping or wrap.
- qwen4_matrix_operands.glsl direct mode still reads LDS, bypasses coopMatLoad with explicit lane mapping. It does not eliminate LDS. Do not assume FP16 fragment mapping works for INT8 operands.
- Inactive panels already skip some WMMA: panels=(n+15)/16. Optimize remaining staging and inactive work rather than duplicating existing logic. All workgroup barriers must remain uniform.
- Original fork and RDNA4 both already use grouped MoE, fused dequant and cooperative matrix. Original K64 vs experimental K32 is not proven regression cause. graph_prefill.rb schedules matrix attention for batch multiple16 and matrix_partials, partitions 128 keys, delta/convolve paths, projection tile8 or1. RDNA4 adds committed/long-context/policy abstractions. Profile actual costs, not assumptions.
- PrefillPolicy.wmma_variants(backbone,routed,env): direct requires backbone128/routed64, stream requires routed64; routed suffix _k32 or _direct/_stream; dense/backbone suffix 64 or _direct. Integrate precision without breaking existing variants or callers. Check all pipeline compilation, registration, specialization, feature enablement, dispatch and descriptor generation sites.
- PrefillPolicy checkpoint default8192, draft window2048, inject32; short mode26 parity-corrected DFlash2 only, batch>=4096, no ordinary/split/loop/replay. Preserve these constraints and tails.

Relevant paths (verify existence/current names): shaders/qwen4_routed_wmma.comp, qwen4_dense_wmma.comp, qwen4_backbone_wmma.comp, qwen4_matrix_half.glsl, qwen4_fragments.glsl, qwen4_matrix_operands.glsl, tile_dot.glsl, qwen4_iq4_matrix_prompt.comp, qwen4_scores_matrix.comp, qwen4_sparse_matrix.comp, qwen4_sparse_matrix_end.comp; lib/citron/prefill_policy.rb, graph_prefill.rb, committed_prefill.rb, long_context_prefill.rb; diagnostics/bench-qwen4-expert-prefill, check-rdna4-prefill, rx9070-matrix.rb; benchmark.md, docs/VALIDATION.md, docs/evidence/2026-12-13-logs/prefill-profile.log and benchmark-runs.jsonl. Discover native Vulkan pipeline and shader build files via rg, not guessed paths.

## Cross-engine analysis
### Strata
Historical Windows reference flags STRATA_HIP_WMMA=1, STRATA_KV_ROT=1, STRATA_PF_FUSED=1, STRATA_SELECT_WMMA=1, STRATA_PIN_BY_NEED=1, STRATA_PREFILL_RING=96. Linux HIP_VISIBLE_DEVICES=0, STRATA_HIPBLASLT_TABLE=off, STRATA_HIP_WMMA=1. Exact implementations not verified (branch lookup failed). Transfer concepts only: native matrix math, fusion, shape-aware dispatch, bounded workspace reuse, residency. Do not copy ring96 or KV rotation blindly. Earlier K8V4 WMMA microbenchmark improved but full serve regressed and was reverted.
### Lucebox (source inspected)
https://github.com/Luce-Org/lucebox commit f31770f9469fdb29fe3a83cdc0f053f134ed782e. Paths below under server/deps/llama.cpp/ggml/src/ggml-cuda/ unless noted.
- mma.cuh lines1246/1255/1381: gfx12 __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12. FP16 FP32 accumulation line1141, BF16 line1176. mmq.cuh lines4469–4474 IQ3_XXS traits load_tiles_iq3_xxs, vec_dot_q8_0_q8_1_mma with MMQ_Q8_1_DS_LAYOUT_D4, DP4A fallback. Actual Qwen4 dispatch not traced.
- mmq.cuh around3949: packed IQ3 grid reconstruction via get_int_b2, iq3xxs_grid, unpack_ksigns(aux32>>(7*l)), __vcmpne4 and __vsub4(grid_pos XOR signs,signs). Store packed signed values separately from scales `(ls*d+d/2)/2`, ls=aux32>>28. AMD matrix layout MMQ_MMA_TILE_X_K_Q8_0. Reconcile GSQ-RCO packing and Q8 vs GGML Q8_1 before adopting.
- mix-wmma-moe.cu is FP16 WMMA for ROCmFP2/FP3 MIX, NOT IQ3 INT8. GPU builds compact expert/first-route tiles (76–97), adaptive BN route tile (521+): mean_routes>=128 ->128 else64, plain2 and mean<48 ->32, unsupported MIX32 fallback64; 96 template exists. Route dimension BN is distinct from K32/K64 staging. Skip inactive 16-route fragments (309). Reuse route descriptors and gathered activations across projections (490+); avoid large FP16 global workspace in Citron unless measured.
- server/src/qwen4exp/qwen4exp_graph.cpp: MoE combine folded into next HC_COMBINE_NORM (2128; last-bit numerical change, guarded), attention gate fusion (1434), packed prefill T>=128 with contiguous FP16 K/V (1121+), QSA/KVFlash variants, maskless dense (1369), WMMA key blocks (1391), split prefill pipelining (1926). Direct quantized attention not verified.
- server/src/qwen35/prefill_helpers.h: default ubatch512, deterministic chunk boundaries, pool trim8192 (source comment 125K R9700 32GB kept28.1GB), mask live width and maskless causal buckets. Useful later, not mandatory for INT8.
### Radiance
EXL3 alternative low-bit representation and fused scheduling may inspire future work. Source not inspected. Do not claim verified optimization details. PFlash prompt compression is a separate approximate feature, excluded from exact P8K target. Respect upstream licenses and attribution.

## Mathematical design
For each compatible scale block b, compute y=sum_b(sw_b*sa_b*sum_k(qw_k*qa_k)). Use signed integer operands and non-saturating INT32 partial dot products. Convert partial results to FP32 and multiply row-specific weight scale and token-specific activation scale before accumulating across blocks. Never accumulate across different scales then apply a single scale. A 32-element signed INT8 dot has conservative magnitude bound 32*128*128=524288, safe in INT32. Verify actual scale boundaries, grid range and affine corrections; unsupported formats fall back to FP16. FP16 rounding differs from integer reconstruction even when mathematically equivalent; validate tolerances and model quality, not promise bit identity. Stage compact packed INT8 and separate scales; compare direct loads vs LDS, minimize barriers and registers. Preserve fused gate/up and down output behavior.

## Ranked canonical Pareto backlog
P8K-00 mandatory time-boxed source/bottleneck baseline (no extended research or user gate). Capture shader timing, ISA, VGPR/LDS, occupancy, barriers and matched baseline. Implement P0 together in one patch.
1. P8K-01 native INT8 WMMA (P0).
2. P8K-02 specialized IQ3_XXS packed reconstruction (P0).
3. P8K-03 direct fragment loading/reduced LDS (P0).
4. P8K-04 existing config optimization (P0).
5. P8K-05 adaptive MoE route geometry (P0).
6. P8K-06 physical batch optimization (P0).
7. P8K-07 remaining operator fusion (P1).
8. P8K-08 double-buffered operand preparation (P1).
9. P8K-09 grouped/persistent expert scheduling (P1).
10. P8K-10 bounded prefill workspace/ring reuse (P1).
11. P8K-11 delta/attention math (P1).
12. P8K-12 FP8/INT4 (deferred).
13. P8K-13 prepared quantization layout (P2, optional).
14. P8K-14 adaptive weight/KV residency (P2).
15. P8K-15 KV rotation (P2).
Earlier patch IDs 01A capability complete, 01B isolated primitive previously supplied but not GPU validated, 01C FP8 deferred, 01D GPU harness pending, 02A reconstruction, 02B scaling, 03A geometry, 03B dispatch, 04 inactive fragments, 05 benchmarks, 06 regression/docs. These are historical subdivisions, NOT separate delivery requirements. Supersede with one integrated patch. Include P1 changes only when directly useful and safe; avoid unrelated rewrites.

## Implementation contract for local coding agent
- Read AGENTS.md, repository policies, current git status and main revision. Preserve unrelated user edits. Inspect any already applied capability/primitive patches; do not duplicate them.
- Implement native signed INT8 cooperative shader(s) with exact scale handling, packed IQ3 and Q8 loading, compatible gate/up/down fusion and FP16 fallback for unsupported format/shape/device. Check compiler support, actual feature enablement and wave32 pipeline creation. No silent fallback when explicit experimental mode cannot be honored: report clear reason; auto mode may choose fallback.
- Implement adaptive expert tile selection using actual expert route counts, candidate16/32/64/128, no unnecessary host readback. Coordinate descriptor packing, workgroup dimensions, job arrays, output mapping, workspace and pipeline registration. Do not confuse route width with K staging. Skip inactive panels safely.
- Proposed env `CITRON_RDNA4_PREFILL_MATH=fp16|int8|auto` (default fp16), `CITRON_RDNA4_EXPERT_TILE=auto` (existing geometry default). Validate names against existing conventions. Auto must only select validated supported paths. Preserve all existing ordinary/speculative/short-tail paths and memory budgets.
- Compile all variants, validate SPIR-V and confirm cooperative matrix integer operands and non-saturating accumulation. Inspect ISA for native WMMA rather than scalar fallback where tools allow. Add deterministic tile tests including signed extremes, scale changes, zero scales, mixed formats, inactive jobs, route boundaries, down/gate/up, and random real GGUF blocks. Test runtime feature gating and invalid configs. Avoid prolonged CPU/GPU intermediate comparisons; use targeted oracle and end-to-end correctness.
- Consolidated benchmark matrix: ordinary and DFlash2, cold actual prompts 4K/8K/16K/32K/64K/128K; separate experimental256K. Physical batch512/1024/2048/4096/8192 if safe. Existing configs default/wave2, backbone64/128, routed32/64, direct/stream supported combinations. Do not run exhaustive Cartesian product: use Pareto screening and top configurations. Three repeats for final matched comparisons, warmup separately, report median and variability. Record prompt/decode t/s, TTFT, wall, VRAM/GTT/RSS, cache reuse, acceptance, shader timings. Preserve decode within proposed 2% tolerance accounting for variance. Test JSON/UTF8/stop/tool calls, greedy outputs where equivalent, reduced-precision quality, DFlash2 state, cancellation/recovery and focused soak. No device loss, memory leaks or guard bypass.
- Target >=8000 cold actual prompt t/s at representative 8–16K, not synthetic cache hits. If target missed, report measured bottlenecks and best safe improvement; do not fabricate success. Keep FP16 stable default until validation supports promotion.
- Update benchmark.md, validation/status docs and README only with measured results and clear experimental labels. Keep concise. Run repo tests, static analysis, git diff --check, privacy guards. Produce one `p8k-int8-full-implementation.patch` (git diff including new files, no author metadata), or separate privacy-compliant PR if requested. Provide one local validation command/script and final evidence report. Do not stop for intermediate approvals or diagnostics.

## Status and limitations at handoff
P8K-01A user-run capability probe passed. Earlier isolated P8K-01B primitive patch was supplied; prior assistant reported portable tests 2/102 assertions/0 failures but shader compilation and GPU execution pending; verify actual local files/results. Full integrated INT8 implementation has NOT been produced, no production integration or adaptive dispatch confirmed, no commits/pushes made by this planning thread. Current source inspection limited to selected files; exact Strata/Radiance source and full Lucebox runtime dispatch unverified. Performance estimates, thresholds and milestones are proposed, not measured. Local agent has actual repository and GPU and should complete implementation and consolidated validation directly. No additional user approval required.
