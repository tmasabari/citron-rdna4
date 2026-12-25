# GSQ-RCO versus Radiance weights — Citron-RDNA4 research context

**Evidence snapshot:** 2026-12-24. **Scope:** Qwen4-35B-A3B and Muse Glimmer 1.5 30B on a single RX 9070 (gfx1201), 16 GiB VRAM, native Linux/RADV Vulkan. Reviewed Citron-RDNA4 main at `6aeb8f5b9aed6258cdeb2edb4842de0ec8e0ef7d`.

This is a comparative research context, not a new supported-model declaration, implementation ledger, release gate, or performance certification. [PROJECT](PROJECT.md), [STATE](STATE.md), [EXPERIMENTS](EXPERIMENTS.md), [VALIDATION](VALIDATION.md), and [benchmark.md](../benchmark.md) retain ownership of scope, status, experiments, validation and Citron measurements respectively. Use issues/PRs for actionable follow-up.

## 1. Executive summary

**Recommendation: retain the original GSQ-RCO GGUF weights as Citron-RDNA4's quality-first baseline; investigate Radiance's execution strategy instead of assuming its weight format is required for comparable speed.**

- **Quality evidence favors GSQ-RCO as a baseline, not necessarily as the intrinsically superior quantizer.** ISTA-DASLab publishes task-level recovery against BF16 for the exact released files. Qwen4 IQ3_XXS/IQ3_S recover 100.2%/98.4% of its five-task average; Glimmer 1.5 IQ3_XXS/IQ3_S recover 99.7%/98.8% of its three-task average. Above-100% recovery is not proof of improvement over BF16. Small differences may be sampling noise.
- **Radiance IQR-V4 is a credible alternative.** Its author reports extensive teacher-forced distribution-fidelity evaluations; selected independent publishers also report task evaluations. The available evidence does not establish that RAD IQ3R, IQ3R-L, MX3.2 or IQ4R is quality-equivalent to the corresponding GSQ-RCO checkpoint under matched workloads.
- **Memory is the strategic differentiator for 16 GiB.** Qwen4 GSQ-RCO IQ3_XXS targets approximately 13.07 GiB of GPU weights (excluding the MTP head and other overhead). StillDeadcode's IQ3R-S/IQ3R RAD estimates are 17.8/18.9 GiB, respectively. Higher RAD precision can require host expert placement. Its low-bit IQ2R variants fit more readily but have much larger reported KL divergence. Different packaging makes the estimates directional, not exact memory-fit proofs.
- **Citron already has the foundation.** Native GGUF parsing, IQ block decoding/compact packing, Qwen4 expert operations and wide prefill dispatch exist in main. The public ordinary beta validates a specific GSQ-RCO IQ3_XXS target plus a separately pinned IQ4_NL PLE. No new container, model download or requantization is needed to investigate that baseline. IQ3_S tensor dispatch support is not certification of the full IQ3_S checkpoint.
- **Preserve quality while improving speed.** Compare the same original weights across Citron and a compatible reference engine first; evaluate RAD independently as a different-weight deployment. Prioritize actual successful tasks per minute, cold/warm prefill, long-context correctness, memory safety, and sustained decode rather than peak speculative token rate.
- **Defer native RAD import and a new quantizer.** IQR trellis and GGUF IQ blocks are different encodings. Only explore a RAD-specific loader/kernel path if controlled measurements identify a compelling unmet need. If interoperability is explored, distinguish lossless transport of existing GGUF values from requantizing them.

**Decision requested for future research:** investigate whether existing Citron-RDNA4 Vulkan kernels and scheduling can match or close the practical gap to Radiance while preserving the exact original GSQ-RCO weights and the 16 GiB hardware objective. This note does not authorize code changes, production-default changes or new support claims.

## 2. Weight-format and quantization comparison

| Dimension | ISTA-DASLab GSQ-RCO GGUF | Radiance IQR-V4 / RAD | Implication for Citron-RDNA4 |
|---|---|---|---|
| Artifact | Standard GGUF v3 with per-tensor types; Qwen4 PLE separate shard, Glimmer vision/drafter separate | RAD2 container with model metadata, weights and optional drafter/vision | Retain GGUF path; do not confuse a container with a quantization algorithm |
| Quantizer | Gumbel-Softmax scalar quantization learns code assignments and scales; standard scalar blocks | Hadamard-rotated trellis codes; GPTQ/Hessian calibration or other recipes, depending on creator | Cannot interpret an IQR block with an IQ decoder |
| Bit allocation | Riemannian constrained optimization chooses tensor encodings under size budget | Recipe-defined mixed precision; some builds optimize band/projection choices using KL or rate-distortion search | Optimize the runtime for actual per-tensor mix, not filename alone |
| Quant names | IQ3_XXS/IQ3_S are whole-build labels, not a guarantee that every tensor is that encoding | IQ3R/IQ4R labels may describe expert or recipe tiers; trunk, head, PLE and vision may use different precision | Compare actual type histograms, sizes and residency |
| Calibration | Model-generated data and task-oriented optimization, including agentic traces as described by DASLab | Varies by builder; StillDeadcode's Qwen4 build uses 12.32M calibration tokens with long agentic traces | Pin model revision, recipe and calibration provenance |
| Quality evaluation | BF16 task recovery on public benchmark suites with repeated samples where documented | Mean/tail KL, top-1, perplexity; selected task suites and community agent tests | Both fidelity and task outcomes matter; neither is a substitute for the other |
| Qwen4 PLE | Separate BF16 (40.96 GB) or Q8_0 (21.76 GB) tables; published recovery uses BF16 | Common RAD builds use E4M3 PLE (~19.07 GiB), host mapped or streamed | PLE is a separate quality/memory variable; Citron's tested IQ4_NL PLE is not the DASLab BF16 table |
| Embedding / output head | BF16 token embedding in host memory; output head searched separately | May keep embedding on host and head in INT8/BF16 or another recipe-specific format | Audit head and embedding separately; never assume tied or same precision |
| Speculation | Qwen4 MTP or external DFlash2; Glimmer external DFlash2 | Native MTP/DFlash2 packaged in many builds | Compare draft-disabled target first, then matched draft verification |
| RDNA4 execution | Existing Citron Vulkan packed kernels, reference GGUF engines and compatible implementations | Optimized HIP/RDNA4 kernels, trellis layouts and model-specific scheduling | Adopt proven algorithmic ideas only after licensing, correctness and profile checks |
| Interoperability | Standard GGUF permits compatible runtimes to preserve original quantized values | Native RAD importer/decoder depends on model plugin and kernel support | Investigate lossless repacking only if needed; no blind GGUF-to-IQR conversion |
| Portability | Broader ecosystem, subject to architecture and tensor support | Runtime-specific container and layouts | Maintain minimal dependency footprint and existing model workflow |

Sources: [S1–S3](#sources), [S4–S7](#sources), [S11–S12](#sources).

### Why names are not interchangeable

IQ3_XXS and IQ3_S are GGUF encoding names also used to name the entire GSQ-RCO mixed-precision build. IQR-V4 is a different rotated trellis encoding. An optimized mixed-bit allocation for GSQ need not transfer to IQR; conversely, favorable IQR KL does not imply the same task recovery as GSQ-RCO. RAD is not necessarily inferior, and no direct comparison here proves superiority.

## 3. Published GSQ-RCO quality and model-weight size

DASLab reports BF16-relative task recovery at reasoning effort xhigh. GPU weight columns below are publisher estimates, excluding token embeddings, vision and speculative heads/drafters; convert decimal GB using 1 GiB = 1.073741824 GB. They are not total peak VRAM.

### Qwen4-35B-A3B (S1)

| Variant | Avg bpw (non-embedding model) | GPU weights (GB / GiB) | AIME25 | GPQA-D | LCB v6 | Terminal-Bench 2.1 | DeepSWE 1.1 | Avg | BF16 recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 16.00 | 69.06 / 64.32 | 95.33 | 88.72 | 70.86 | 61.8 | 62.8 | 75.91 | 100.0% |
| IQ2_S | 2.75 | 11.88 / 11.06 | 92.33 | 86.03 | 68.38 | 57.3 | 57.5 | 72.31 | 95.3% |
| Q2_K_XL | 3.00 | 12.96 / 12.07 | 92.67 | 87.54 | 68.95 | 55.1 | 60.2 | 72.88 | 96.0% |
| **IQ3_XXS** | **3.25** | **14.03 / 13.07** | 95.00 | 87.54 | 71.24 | 62.9 | 63.7 | 76.08 | **100.2%** |
| IQ3_S | 3.50 | 15.11 / 14.07 | 94.33 | 86.20 | 72.19 | 59.6 | 61.1 | 74.67 | 98.4% |

AIME averaged over 10 runs; GPQA and LCB over three. Terminal-Bench (89 tasks) and DeepSWE (113 tasks) each used one seed. All recovery values use the BF16 PLE, not the smaller Q8_0/IQ4_NL table. IQ3_XXS is the preferred first investigation target because it is approximately 1.01 GiB smaller than IQ3_S and no significant quality advantage for IQ3_S is established by these results.

### Muse Glimmer 1.5 30B (S2)

| Variant | Avg bpw (non-embedding language weights) | GPU weights (GB / GiB) | AIME25 | GPQA-D | LCB v6 | Avg (3) | BF16 recovery | DeepSWE 1.1 (one run) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 16.00 | 53.02 / 49.38 | 100.00 | 90.74 | 91.05 | 93.93 | 100.0% | 67.26 |
| IQ2_XS | 2.50 | 8.30 / 7.73 | 97.50 | 86.87 | 85.90 | 90.09 | 95.9% | 65.48 |
| IQ2_S | 2.75 | 9.12 / 8.49 | 98.96 | 87.21 | 90.29 | 92.15 | 98.1% | 61.95 |
| **IQ3_XXS** | **3.00** | **9.94 / 9.26** | 98.96 | 90.40 | 91.62 | 93.66 | **99.7%** | 69.03 |
| IQ3_S | 3.24 | 10.75 / 10.01 | 99.38 | 88.72 | 90.29 | 92.80 | 98.8% | 72.57 |

AIME averaged over 16 runs, GPQA and LCB over three; DeepSWE is reported separately because one run per model is noisy. The BF16 token embedding is 2.69 GB in system RAM. The updated Q4_K DFlash2 drafter is 1.88 GB; projector, KV cache and runtime allocations are additional. These are promising deployment estimates, not current Citron support for Glimmer.

## 4. Radiance quality evidence

### StillDeadcode Qwen4 IQR-V4 series (S4)

One internally comparable series: 5.50M scored positions, 3,029 held-out documents including long agentic traces; BF16 reference and BF16 KV. Exact recipes are published; the evaluation split is private.

| RAD tier | Est. GPU weights (GiB) | Mean KL (lower) | p99 KL (lower) | Top-1 agreement | PPL delta vs BF16 |
|---|---:|---:|---:|---:|---:|
| IQ2R-V4 | 13.4 | 0.11183 | 1.4501 | 88.94% | +1.105% |
| IQ2R-L-V4 | 14.9 | 0.08779 | 1.1557 | 90.19% | +0.703% |
| IQ3R-S-V4 | 17.8 | 0.04156 | 0.5590 | 93.32% | +0.007% |
| IQ3R-V4 | 18.9 | 0.03417 | 0.4572 | 93.91% | +0.052% |
| IQ3R-L-V4 | 20.3 | 0.02998 | 0.4016 | 94.31% | -0.013% |
| IQ4R-S-V4 | 20.6 | 0.02451 | 0.3232 | 94.81% | +0.077% |
| IQ4R-V4 | 21.5 | 0.02164 | 0.2844 | 95.12% | +0.035% |
| IQ5R-V4 | 25.2 | 0.01498 | 0.1929 | 95.94% | +0.008% |
| IQ8R-V4 | 35.4 | 0.01219 | 0.1550 | 96.35% | +0.037% |

KL is divergence between next-token distributions (nats, top-512 plus tail in this evaluation); top-1 is reference argmax agreement; PPL is teacher-forced perplexity. Neither metric translates directly into task recovery or probability of success on a long coding session. Tail aggregation can hide divergence within the tail. Compare only within a shared evaluator, reference and corpus.

### Other Qwen4 RAD recipes

| Publisher/build | GPU weights or memory caveat | Mean KL | Top-1 | Evidence and limitations |
|---|---|---:|---:|---|
| rkcth IQ3R-V4 | ~17.5 GiB | 0.04924 | 92.41% | 64,761 scored positions (S5); distinct eval from StillDeadcode |
| rkcth IQ4R-V4 | ~21.1–21.5 GiB | 0.02611 | 94.03% | Same S5 evaluation; task results below |
| rkcth IQ8R | ~36.2–36.6 GiB | 0.01554 | 95.38% | Same S5 evaluation |
| rkcth IQ4.3R-RCO | ~20.31 GiB resident in measured TP1 configuration | 0.020928 | 94.591% | Calibrated mixed trellis; ~20% lower mean KL vs matched 0.026182 uncalibrated IQ4R; independent holdout also improved (S6) |
| davetha MX3.2 | 13.40 GiB expert weights + ~4 GiB others; 20 GiB capped test | 0.0493 | 92.0% | Separate 106,780-position test; ~12% lower KL than own uniform IQ3R (0.0558) (S7) |

Do not compare numeric KL across publishers as a ranking; calibration, corpus, PLE and runtime settings differ. IQ4.3R-RCO is not ISTA-DASLab GSQ-RCO.

rkcth IQ4R-V4 reports BFCL 90.25%, AIME24+25 80.00%, BigCodeBench-Hard 29.05%, LCB v6 50.29%, and 256K recall 30/30. Its four-task average declined only 0.82 percentage points versus its IQ8R control (S5). DASLab's LCB v6 72.19% (IQ3_S) cannot be subtracted from 50.29% to infer a controlled quantization penalty: problem subset, reasoning effort, sampling, budget and evaluation settings must match. Recall is not comprehensive agentic correctness.

### Glimmer 1.5 30B RAD (S8–S10)

| Build / evaluation | Mean KL | Top-1 | Perplexity | Evidence |
|---|---:|---:|---:|---|
| Danielkgr IQ4R | 0.10807 | 91.36% | 6.764 | 21,646 positions; BF16 reference PPL 6.446, identical TP2/i8 KV settings |
| Danielkgr IQ8R | 0.01616 | 97.67% | 6.457 | Same 21,646-position eval |
| Spizzerp recalibrated smaller trunk | 0.0242 | 96.18% | — | 75,520 positions vs an **8-bit** conversion, not BF16; stock comparison 0.0139 / 97.06% |
| dannybastos IQ4R-S-V4 i8head | Not verified | Not verified | Not verified | Patched RX 9070 XT Radiance setup: 195/200 on two small engineering suites (13 tasks, 104 hidden checks across suites); no matched GSQ-RCO/BF16 control |

The community 16 GiB setup is promising and useful for reproduction, not conclusive quality equivalence. Do not apply evaluations of original Muse Glimmer 30B (1.0) to Glimmer 1.5. A full public 1.5 IQ3R quality-equivalent package has not been verified in this review.

## 5. Practical equivalents and engine support

| Target GGUF | Closest RAD by approximate expert precision (Qwen4) | Is quality equality established? |
|---|---|---|
| GSQ-RCO IQ2_S (~2.5 expert bits) | Between IQ2R-V4 and MX2.8 | No |
| GSQ-RCO Q2_K_XL (~2.7) | MX2.8 | No |
| GSQ-RCO IQ3_XXS (~3.0) | IQ3R-V4 | No |
| GSQ-RCO IQ3_S (~3.3) | MX3.2 / candidate IQ3R-L tier | No |

Approximate expert-bit mapping from S13, not overall average bpw or a recommendation to convert. IQ3R-S, IQ3R and IQ4R commonly exceed 16 GiB estimated GPU weights before cache. IQ2R/IQ2R-L leave little headroom and are not quality-proven replacements; a higher tier with explicit expert offloading is an alternative experiment.

| Engine | GSQ-RCO original weights | Radiance IQR weights | Qualification |
|---|---|---|---|
| Citron-RDNA4 | Qwen4 IQ3_XXS exact pinned beta; IQ3_S tensor paths exist | No native RAD path identified in reviewed scope | Main is Qwen4-specific; Glimmer and untested full checkpoints are research |
| llama.cpp | Relevant architecture-supported GGUFs | Not assumed | Reference candidate with pinned revision and identical tensors/PLE |
| Strata | Published Qwen4 GSQ-RCO support; verify exact RDNA4 mode and model | Not assumed | Useful matched-runtime comparator |
| Lucebox | Verify exact stock GSQ-RCO GGUF support per model/revision | Not assumed | Do not equate derivative/finetuned model or re-quant with original |
| Radiance | General GGUF input exists, but exact Qwen4/Glimmer GSQ-RCO execution not verified | Native IQR/RAD | Community Qwen4 2.5.0 import attempt found layout and GGUF block-kernel gaps; later versions not certified by this review |

A community experiment used DASLab's allocation to build a **different**, edited Qwen4 checkpoint with trellis 2/3-bit experts; its mean KL was 0.0892, and the author chose uniform 3-bit expertise instead. This is evidence that a bit allocation is quantizer-dependent, not proof of a quality loss for the stock DASLab model. See S11. Radiance's converter checks architecture-declared encodings against kernel support (S12); general GGUF import is not an assurance of lossless loading for these two families. Upstream Codeberg source access was blocked during this review; available mirror docs and published experiments do not establish current upstream support/non-support for every build.

## 6. What to explore in Citron-RDNA4

### Verified starting point on reviewed main

| Code area | Existing capability observed | Research question |
|---|---|---|
| [GGUF parser](../lib/citron/gguf.rb) | GGUF v3, recognizes IQ1/IQ2/IQ3/IQ4 and K-block tensor IDs | Inventory exact target tensors and unsupported combinations |
| [Weight loader](../lib/citron/weights.rb) | Row sizing, compact tile packing, decoder, mapped weights | Verify packed values vs original GGUF; identify bandwidth/layout overhead |
| [Qwen4 graph](../lib/citron/qwen4.rb) | IQ3_XXS and IQ3_S tile types plus other mixed types; wide WMMA expert formats include both IQ3 types | Quant-aware dispatch, expert ordering/grouping, activation reuse and occupancy; test actual batch shapes |
| [Prefill policy](../lib/citron/prefill_policy.rb) / [graph prefill](../lib/citron/graph_prefill.rb) | Existing policy and prefill instrumentation | Profile bottlenecks before new kernels; measure effective bytes and cold/warm prefill |
| [Native shaders](../shaders) and [compute](../src/compute.c) | Vulkan graph execution, native memory and dispatch | Inspect compact tile access, wave32 utilization, fused ops, GPU submission and synchronization |
| [Model guide](GUIDE.md) | Pinned GSQ-RCO IQ3_XXS + specific IQ4_NL PLE, no automatic downloads | Isolate weight, PLE, KV and drafter effects rather than substituting all at once |

The repository reports 16/32/64K ordinary beta support. The benchmark records separate experimental speculative and Hermes results, not task-quality certification. Preserve 512 MiB guard/reserve policies, single active inference, loopback, no silent fallback, license and dependency pins; experimental 128K/256K and DFlash2 remain opt-in. See [benchmark](../benchmark.md) and [validation](VALIDATION.md).

### Pareto-ranked research questions (not release priorities)

| Priority | Investigation | Deliverable / decision |
|---|---|---|
| P0 | Weight identity & coverage: hash first shard, inspect type histogram, per-tensor shapes, block stride, packed bytes; check all graph paths | Verified matrix of exact supported types. Compare representative dequantized rows to pinned CPU/reference decoder without re-quantization. |
| P0 | Separate PLE/KV/target: same first shard with same PLE and matched KV for engine comparison; trial BF16 PLE vs tested IQ4_NL only as separate experiment | Quality impact by factor, no attribution of cross-PLE differences to target quantization |
| P0 | Matched reference + quality baseline | Compare Citron ordinary with compatible llama.cpp/Strata on identical target and PLE, same tokenizer/template/settings, draft disabled; record task outcomes and errors |
| P1 | Native Vulkan prefill/decode profile | Measure existing compact IQ kernels, expert memory traffic, fused dequant/WMMA, ordering, launch overhead, batch width and hot/cold paths; only propose targeted changes for observed bottlenecks |
| P1 | RAD comparison on the same RX 9070 | Record exact RAD recipe, weight/host placement, KV and draft settings; compare matched task completion, not nominal bits or peak tok/s. Use different-weight results as deployment comparison only. |
| P1 | Speculative validation | Enable DFlash2/MTP after draft-disabled baseline; strict greedy equivalence within an engine, sampled behavior checks, draft acceptance and end-to-end speed/quality |
| P2 | Glimmer 1.5 feasibility | Read-only architecture audit first (dense layers, SWA/global attention, head, tokenizer, vision and DFlash2); separate issue/PR only if benefit and resource budget justify it |
| P2 | RAD interoperability | Audit actual IQR decoder, layout and licensing; investigate only if a new workload or measured advantage warrants a separate path. No mandatory engine/backend rewrite. |

Prefer KISS/YAGNI: optimize the existing supported graph first; retain native Vulkan, reuse the reference artifacts and current tests, and avoid copying large external engines or their code without review. Benchmark the exact target before suggesting adoption of a new weight format.

## 7. Proposed comparison protocol

This is an initial investigation design, not a new binding validation gate. Follow the repository's existing measurement policy.

| Axis | Controlled comparison |
|---|---|
| Hardware | Same physical RX 9070 non-XT, gfx1201; pin actual driver, clocks/power settings, Vulkan/HIP versions; serialize runs |
| Target | Exact GGUF first-shard hash for same-weight comparison; log RAD SHA-256, source revision, recipe and placement for separate deployment comparison |
| PLE / embedding | Match PLE/table precision and hashes wherever practicable; otherwise report difference explicitly. Match embedding/head choices if same tensor set. |
| Execution | Same prompt token IDs, template, reasoning effort, max output, temperature/top-p/top-k/seed; identical stop rules; disable prefix cache for cold runs |
| Context / prefill | 2K, 8K, 16K, 32K, 64K actual prompt as budget allows; total input+output must fit. Separately test opt-in 128K only after ordinary baseline. |
| Decode | Record actual emitted count (e.g. fixed 256/4096-output fixtures where applicable), ordinary and speculative separately; minimum 3 matched performance repeats, median and range |
| Quality | 20 executable software tasks, 50 tool-call probes, 10 long-context retrieval/reasoning tasks; optionally AIME/LCB subset and English/Tamil tests. Use common workload, task limits and repeated sampled runs where practical. |
| Metrics | Passed tasks, failed/looped tasks, tool validity, output tokens/task, TTFT, cold/warm prefill, decode, draft acceptance, wall time and successful tasks/minute |
| Fidelity | Fixed teacher-forced logits vs a pinned CPU/reference path for identical weights, KL/top-1/PPL separately when comparable; inspect first divergence without demanding universal exact floating-point parity |
| Memory | Actual VRAM/GTT/host RSS, resident weights, staging/cache, headroom and lifecycle recovery; no silent fallback or over-budget run |
| Acceptance | No new regression in applicable existing correctness, memory and release checks. Propose performance adoption only when matched gains exceed noise without material quality regression. Any expanded support or numerical thresholds require separate review. |

A 20-task pilot can expose practical regressions, but cannot prove equivalence. Increase sample size and repeat hard cases if results are inconclusive. Track failures and uncertainty, not only means. Preserve sanitized evidence and do not commit model weights or raw private traces. See [VALIDATION](VALIDATION.md) for existing authoritative criteria.

**Next action:** establish the same-weight baseline and source-level dispatch/packing audit (P0). Decide on P1 optimizations from measured causes. No implementation or physical benchmark was executed for this context snapshot.

## Sources

External evidence is publisher/community-reported, not locally reproduced. Links and published values were reviewed during this research conversation; confirm revisions, raw evaluation artifacts and exact checksums before new hardware work.

- S1 — [ISTA-DASLab Qwen4-35B-A3B GSQ-RCO model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
- S2 — [ISTA-DASLab Muse-Glimmer-1.5-30B GSQ-RCO model card](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF).
- S3 — [GSQ](https://github.com/IST-DASLab/GSQ), [RCO](https://github.com/IST-DASLab/RCO), [evaluation guide](https://github.com/IST-DASLab/GSQ-RCO-eval).
- S4 — [StillDeadcode Qwen4 IQR-V4 series](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4).
- S5 — [rkcth IQ4R-V4 with task and KL evaluation](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4), [IQ3R](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ3R-v4), [IQ8R](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ8R).
- S6 — [rkcth IQ4.3R-RCO recipe and ablations](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4.3R-RCO).
- S7 — [davetha MX3.2 recipe and comparisons](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-MX3.2-DFlash2).
- S8 — [Danielkgr Glimmer 1.5 IQ8R](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance), [stock IQ4R comparison in edited-release card](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-Uncensored-IQ4R-Radiance). The IQ4R row quoted is the unedited stock comparator, not the edited variant.
- S9 — [Spizzerp Glimmer 1.5 Radiance recalibration, methods and results](https://github.com/Spizzerp/muse-glimmer-1.5-r9700-radiance).
- S10 — [Community RX 9070 XT local AI measurements and configs](https://github.com/bernardolsp/rx-9070-xt-local-ai).
- S11 — [NeuralNotwerk Qwen4 RAD import/allocation experiment](https://huggingface.co/NeuralNotwerk/Qwen4-35B-A3B-Uncensored-Heretic-v2-Radiance-U3experts-BF16ngram-DFlash2-1M-R9700).
- S12 — [Radiance upstream](https://codeberg.org/StillDeadcode/radiance), [architecture docs from fork](https://github.com/rkcth/radiance/blob/main/docs/ARCHITECTURES.md), [converter docs from fork](https://github.com/GravLabs/radiance-ctools/blob/main/docs/TOOLS.md), [IQR docs from fork](https://github.com/rkcth/radiance/blob/main/docs/IQR.md).
- S13 — [AI Run Lab: Qwen4 on Radiance, expert-bit comparison](https://airunlab.com/en/local-ai/qwen4-radiance/).
- S14 — [Lucebox](https://github.com/Luce-Org/lucebox), [Strata](https://github.com/Niko1221/Strata), [llama.cpp](https://github.com/ggml-org/llama.cpp).
