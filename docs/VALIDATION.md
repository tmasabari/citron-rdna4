# Validation, release gates and privacy

This is the normative acceptance contract. [State](STATE.md) records what has passed; CI is not physical GPU evidence. Do not publish until every mandatory gate is satisfied at the final immutable candidate.

## Mandatory gates before publication

| Gate | Acceptance evidence |
|---|---|
| R0 identity | New independent non-fork repo, default main from a sanitized source snapshot, Issues enabled; original repo unchanged. |
| R1 build | Clean clone recursive with Git LFS fetched for deps/qwen4-langfix; rake release_check passes (native, portable, Ruby suite, every production SPIR-V validated); clean-machine headless install. |
| R2 correctness | Stable greedy expected-token fixtures and same-token reference/logit investigation of the known 21/23 top-1 result; no unexplained critical divergence other than the explicitly deferred issue #6. Sampled outputs finite and valid, stop/UTF8/tool behavior. Issue #6 scalar/batch divergence is a beta non-blocker by maintainer decision; this does not establish parity or waive other R2 requirements. |
| R3 physical fit | 16K/32K/64K near capacity (input plus output within cap) at approved batch, measured >=512 MiB reserve, no unintended spill, guard rejection and recovery. 3 repeats, 4096-output generation where room allows. |
| R4 server | Cold/warm/session-isolated cache parity, JSON and SSE errors, monitoring routes before/during/after inference, alias, cancellation and rewind/edited prompts, llama-swap switch/restart. 30 min minimum soak + 50 requests; no OOM, stale state or sustained memory growth. |
| R5 supply chain | Review pinned dependencies/notices, source-only tag, reproducible source checksum and commit pin, CI passed at candidate SHA, no weights/secrets, redacted evidence. |
| R6 publication | Maintainer verifies all prior gates on same immutable candidate SHA; create annotated v0.1.0-beta.1 tag; mark GitHub release prerelease. Do not tag if any gate failed or unknown. |

A 128K ordinary smoke is historical evidence only. No XTX physical validation is required for the RX 9070-only beta. See [project scope](PROJECT.md) for performance policy.

## Local execution

From clean clone, fetch the pinned LangFix LFS object (`git -C deps/qwen4-langfix lfs pull --include=langfix_v4.pt`), stop all other GPU engines. Set CITRON_MODEL and CITRON_GPU to verified values. Capture git rev-parse HEAD, git submodule status --recursive, ruby -v, glslc --version, vulkaninfo --summary, lspci, model SHA256, DRM card and idle VRAM/GTT. Run JOBS=8 rake release_check and diagnostics/rx9070-matrix.rb --help before using pinned exact CLI. Run ordinary matrix at 16/32/64K with batch 32/4096/4096; use distinct fixed synthetic near-limit fixtures plus stable reference oracle. Include 22K/4096-output at 32K or 64K, 3 warmup-excluded repeats per configuration.

Start each profile sequentially via deployment/rx9070/serve-ordinary.sh; run ruby diagnostics/rx9070-api-smoke.rb and ruby diagnostics/beta-api-smoke.rb. Test genuine disconnected SSE, prompt edits, context overrun, competing GPU allocation guard with safe controlled limits, sampled generation and repeated requests. Capture actual peak VRAM/GTT, process RSS and per-request counters. Stop server before switching. Run llama-swap config validation and actual switching, then re-run smoke. Record failure details rather than masking errors.

Run security review of network surface, GGUF trust boundary, logs, HTTP request validation, and dependency licenses; fix critical findings before publishing. CI is not GPU evidence. Record exact commands, source hash, model hashes, driver, fixture hashes, outcomes and redacted logs in docs/STATE.md or linked evidence. If unresolved correctness remains, narrow supported mode with owner approval or keep release blocked.

## Physical validation and reproduction

### 1. Verify build and source

```sh
git lfs install --skip-repo
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive
git -C deps/qwen4-langfix lfs pull --include=langfix_v4.pt
git rev-parse HEAD
JOBS=8 rake release_check
ruby diagnostics/check-public-tree.rb
ruby diagnostics/check-public-history.rb
```

No GPU inference is needed for build CI. Record actual driver/device properties locally. Set CITRON_MODEL, CITRON_GPU and CITRON_DRM_CARD (matching selected GPU sysfs directory) using local enumeration. Stop other GPU engines. Use a clean shell with ordinary flags.

### 2. Run a reproducible ordinary benchmark

Set PROMPT to a preformatted synthetic raw prompt file, actual length within context minus generation. Do not pass private chats. With explicit context/batch and mode, the matrix avoids historical experimental defaults:

```sh
export CITRON_HOST_STAGING=1 CITRON_VRAM_GUARD_MIB=512 CITRON_VRAM_RESERVE_MIB=512
ruby diagnostics/rx9070-matrix.rb --modes ordinary \
  --model "$CITRON_MODEL" --gpu "$CITRON_GPU" --drm-card "$CITRON_DRM_CARD" \
  --prompt "$PROMPT" --contexts 32768 --batches 4096 \
  --limit 256 --warmups 1 --repeats 3 --temperature 0 --seed 42 --hash-models
```

Use --dry-run to inspect the planned commands. Run separately at 16384/32 and 65536/4096 with matching prompt fixtures. Use explicit --experimental on both the matrix and direct benchmark wrapper for research modes; inspect --dry-run first. Ordinary acceptance does not opt in. The historical default matrix includes experiments, so specify --modes ordinary and explicit context/batch or explicitly opt in. For the full gate driver set CITRON_PROMPT_16K, CITRON_PROMPT_32K, CITRON_PROMPT_64K, CITRON_PROMPT_22K to synthetic fixtures sized by the actual tokenizer (near-capacity within 2048 tokens and leave 256 output; 20K–24K fixture allows 4096 output).

```sh
bash diagnostics/beta-acceptance.sh
```

The driver checks model hashes, builds/tests, sequential matrix, exact output count and sampled VRAM reserve, API and soak. Output stays under ignored build directories. Early EOS is not a sustained generation pass.

### 3. Required acceptance

- Independent CPU reference/logit investigation and stable greedy token fixtures; batch differences and 21/23 top-1 comparison are unresolved.
- Near-limit actual inference at all three ordinary profiles, three repetitions, headroom at least configured 512 MiB, guard rejection/recovery, no silent fallback.
- JSON/SSE, cache edit/rewind/isolation, stop, sampled generation, real disconnect and recovery, llama-swap switching; at least 30 minutes and 50 requests on long profile, memory trend review.
- Final clean install and CI, security/license/source-only release checks.

Use [beta gate contract](#mandatory-gates-before-publication) for exact release criteria. Use [comparison protocol](#benchmark-comparison-methodology) for matched engine workloads. Historical experimental diagnostics are in [PF08](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/rx9070/PF08-CORRECTNESS.md), [DFlash2](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/rx9070/DFLASH-RDNA4-PARITY.md) and [prefill](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/rx9070/PF06-PF08-OPTIMIZATION.md); no relaxed thresholds or active KV streaming claims.

Publish only anonymized compact evidence: source, model and fixture hashes; backend/driver, actual input/output, timing boundaries, median/range, memory counters and correctness. Keep raw logs outside Git.

Replay current-format soak evidence with `ruby diagnostics/soak-validation.rb SOAK.jsonl`. Legacy logs lacking boundary metrics are partial only. See [remediation](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/release/REMEDIATION.md) for the targeted hardware closure sequence.

## Final release closure

Keep raw evidence under ignored `build/` directories. Do not publish until all mandatory gates in [BETA.md](#mandatory-gates-before-publication) pass. No repeat full soak solely for documentation or shell-tool changes; retain exact evidence and prove the production inference source is unchanged. If it changes materially, repeat relevant physical gates.

### Local checks

1. Verify clean source and approved public Git identity. Fetch the pinned LangFix LFS object (`git -C deps/qwen4-langfix lfs pull --include=langfix_v4.pt`), then run `rake policy_test`, `JOBS=8 rake release_check`, public tree/history checks, and record the commit and submodule pins. A clean recursive checkout on a target machine is still required for R1.
2. In a clean ordinary environment, run the 16K launcher on a dedicated port and both API smoke tests. Verify status context 16384 and draft disabled. Stop it before starting llama-swap.
3. Export `CITRON_ROOT="$PWD"` plus the verified model and Vulkan GPU index; launch `llama-swap -listen 127.0.0.1:8090 -config deployment/rx9070/llama-swap.yaml`. In another terminal obtain its actual PID from `ss -lptn 'sport = :8090'`; run `ruby diagnostics/beta-swap-smoke.rb http://127.0.0.1:8090 PROXY_PID`. This tests 16K→32K→64K→16K, directly checks each backend status, requires the previous process gone, and compares the first and final 16K message. It assumes Linux /proc and direct child/descendant ownership; if the proxy uses a different launch topology, inspect the backend processes manually rather than weakening the gate. Keep other inference engines stopped. Stop the dedicated proxy after testing.
4. R2: recover the original 23-token artifact if possible and compare identical token IDs with the CPU and GPU fixed-logit paths. Repeat the regenerated fixture and investigate positions 2 and 14; preserve low-margin evidence and localize the first diverging operation. The grouped GPU fixed-logits diagnostic is not production graph equivalence; use production teacher-forced candidate traces and diverse synthetic prompts, compare matched positions and precisions, validate greedy/sampled/stop/UTF8/tool behavior. No blanket near-tie waiver. See [REMEDIATION.md](https://github.com/tmasabari/citron-rdna4/blob/83dea1ba76c84471843b6fde40f2bdd94b96dd19/docs/release/REMEDIATION.md). Issue #6's known scalar/batch divergence is explicitly deferred as a beta non-blocker by maintainer decision; other unexplained critical divergence still blocks release. Do not claim full parity.
5. R0: historical unreachable objects/workflow metadata require GitHub-side review; local guards cannot erase prior disclosure. Do not import legacy history. Review source, network boundary and dependency notices. Never distribute weights or binaries with this beta.

### Source package (not publication)

After committing the reviewed source, run `bash diagnostics/package-beta-source.sh`. It validates the clean tree, public metadata, pinned initialized submodules, checks for common tracked model/binary/archive extensions, and writes an unapproved source archive, COMMIT, SUBMODULES and SHA256SUMS under `build/release-source/`. The archive intentionally excludes submodule contents; clone the exact commit recursively. The same script is used by the manually triggered beta-source workflow. Recheck CI for the exact final commit. Archive checks are guardrails, not a comprehensive legal or secret audit.

Only after all gates pass and approval is recorded, create the annotated `v0.1.0-beta.1` tag at the verified commit and publish as a prerelease with the checked source archive and checksums. No automatic tag or release.

## Benchmark comparison methodology

### Historical Strata reference on RX 9070

Anonymized maintainer-reported measurements from Dec 8–12, 2026. These are physical observations on the same RX 9070 class and test board as Citron, not a new controlled comparison. Raw logs and local identities are not included. Strata uses HIP, a prepared target/PLE representation, and native MTP; Citron uses Vulkan GGUF and DFlash2. Both are Qwen4-35B-A3B GSQ-RCO IQ3_XXS-family configurations, not guaranteed byte-identical effective weights.

| Parameter | Earlier Strata INT8 | Newer Strata Q4_0 |
|---|---|---|
| Engine | Q4 Lite HIP 0.1.76 | Q4 Lite HIP 0.1.78 / patched |
| Allocated context | 131072 | 131072 |
| KV | int8 | q4_0 |
| Resident KV | 24576 (batch-3 configuration) | 16384 |
| Physical prefill | Automatic historical configuration | 16384 |
| Server batch | 3 for recorded 4653.5 PP | 1 |
| MTP / spec | 4 | 5 |
| Suffix draft / lookup max / chain | 8 / 32 / 5 | 5 / 16 / 5 |
| Spec min p / lookup chain min | 0.5 / 3 | 0.5 / 3 |
| VRAM reserve | 348 MiB | 348 MiB |
| PLE | Historical prepared checkpoint | mmap |
| Expert residency | 8871 slots reported in batch-3 run | 10240/10240 |
| Physical measured fresh PP | 21,198 tokens: 4653.5 tok/s (batch 3); separate single-slot 4928.5 | 22,325 tokens: 4081.3 tok/s |
| Physical measured TG | 41 tokens at 107.2; separate long segment 22,436 at 139.6 | 6,441 at 197.3; 4930/5707 proposals accepted (86.38%) |

Separate observations: earlier 46-input/4096-output HTTP benchmark ~139–140 tok/s end-to-end; Q4_0 peak segment 4164 tokens in 20.765 s (~200.5 tok/s). These are not matched to the Citron live segments. The older INT8 baseline must not be used alone to represent tuned Strata.

The upstream XTX reference comes from [original base revision](https://github.com/kazuho/citron/blob/1dae5ce55c21ef3165d47774005605222fc0f6f6/benchmark.md), measurement revision 96819db, 65,024 fresh input, 256 generated, 256K allocated context, greedy, batch4096, adaptive width-8 Q8_0 DFlash2 in draft mode. XTX has 24 GiB; the upstream DFlash2 report lists peak 17.06 GiB. That allocation is beyond the nominal 16 GiB RX 9070 capacity. Do not transfer XTX capacity assumptions.

### Matched comparison plan

A new matched three-engine run is outstanding. First compare Citron and Strata on RX 9070 using only one resident engine at a time. Repeat on XTX if available; otherwise use published XTX context separately. Record exact source/build, backend, GPU, driver, target and PLE hashes or explicit pack differences, KV precision, context allocation, resident KV and headroom. Use an identical frozen synthetic prompt, tokenizer, preformatted token IDs and generation constraints where supported. If packing changes or token sequences cannot be matched, label the comparison observational.

| Fixture | Context | Output target | Purpose |
|---|---:|---:|---|
| Short deterministic | 16K | 256 | Stable token and reference correctness |
| Short throughput | 16K | 4096 | Sustained decode |
| 20–24K synthetic | 32K | 4096 | Fresh prefill and decode |
| 65,024-token English/Python | 64K | 256 | Same upstream fixture with common fitting context |
| Fixed cached append | 64K | 256 | Reuse, rewind, state parity |

Original XTX used 256K for its headline; 64K allocation changes memory/schedule behavior. Publish common-context runs separately from original headline rates. A 65,024-input fixture plus 256 generated fits 65,536 only if the actual tokenizer count and all template tokens are included. Do not force 128K or 256K speculative execution past memory guard.

For each mode: one warmup, at least three measured repetitions, alternating engine order, cold/warm file cache and session cache reported separately. Fix temperature, seed, penalties, output cap and reasoning setting. For different speculative methods measure actual emitted tokens/seconds, accepted/proposed, time-to-first-token and correctness; acceptance ratios alone are not equivalent. Record early EOS as an incomplete test, do not hide it. Report medians and ranges. Include board-wide VRAM/GTT, RSS and memory sampling interval. Treat CPU-reference logits, exact stable fixtures, cache parity and sampled distribution tests as separate quality criteria.

Citron PP is full prompt-evaluation time; TG excludes the first emitted token. Strata prefill, engine decode and HTTP end-to-end timings may use different boundaries. Preserve those labels. Use [validation guide](#physical-validation-and-reproduction) and [benchmark](../benchmark.md). Do not publish raw personal prompts, paths, or identifiers.

## Public repository portability and privacy

The repository must contain portable implementation and instructions, not an operator's workstation configuration. Provide model paths and the discrete Vulkan index explicitly; obtain the DRM card from local enumeration. Relative build paths and loopback URLs are portable. External comparison engines inherit device selection from the environment. Do not commit local environment files, private IPs, usernames or home/storage paths, device PCI addresses, serial numbers, credentials, raw logs, prompts or weights.

Keep anonymous hardware class, OS/driver versions, memory sizes, model hashes and aggregate benchmark timings as historical test evidence, not required configuration. Historical benchmark metadata deliberately omits local GPU enumeration. Compact evidence is allowlisted by the collector; review it before committing. Logs and metadata emitted during normal tests can contain local paths and must stay under ignored build directories until reviewed.

Run:

    ruby diagnostics/check-public-tree.rb
    ruby test/public_tree_test.rb

CI and release_check run the guard. It checks common textual patterns in the tracked working tree only; it does not prove absence of secrets, scan submodule contents, or erase existing Git history. Review any historical Git commits and external copies separately before representing the whole repository history as sanitized.

### Clean history policy

Do not merge or fetch legacy development history into this public repository. New publication starts from a root snapshot with upstream MIT attribution and pinned submodule links. Configure Git to use a GitHub-provided noreply email (or approved project bot identity). Never publish personal contact details or local author metadata. Keep legacy commit references as evidence labels only, not links to private work or old public objects. A history reset removes reachable ancestry from branch history, but cannot erase existing external clones, cached objects or old Actions metadata; verify hosting-side cleanup separately.

The CI public-history guard checks every ancestor of the candidate HEAD for a GitHub noreply author and committer address. It deliberately refuses shallow history. A noreply address does not conceal the public GitHub account or guarantee anonymity. This guard does not audit other branches, tags, GitHub caches, or third-party submodule histories.

### Pre-push protection

Enable the checked-in hook per checkout with `git config --local core.hooksPath .githooks`. Verify configured author and committer names are public GitHub logins matching their GitHub noreply addresses (not personal display names). The hook checks exact new commit trees and reachable metadata, including annotated tagger identity, commit messages and symlink text, before Git sends refs. Do not bypass it. It remains a pattern-based guard, not a complete secret scanner; direct REST writes and --no-verify bypass local hooks. Old unreachable objects and CI logs require separate hosting-side remediation. No raw private data or legacy ancestry should be imported.

## Third-party provenance and redistribution

- Citron: https://github.com/kazuho/citron ; MIT; copyright Kazuho Oku 2026, retain LICENSE and all relevant notices. Independent changes remain MIT.
- Optimized source baseline: independent sanitized snapshot of the RDNA4 development work; original MIT notice retained.
- llama.cpp submodule (including ggml and optional UI): https://github.com/ggml-org/llama.cpp ; pinned by gitlink. Native extension statically links llama/ggml. Audit all relevant pinned notices, including nested dependencies, before shipping binaries.
- LangFix submodule: https://github.com/yi-sudo/qwen4-langfix ; pinned by gitlink. Verify exact pinned repository license and bundled langfix_v4.pt redistribution terms before packaging. Do not distribute either binary or weights until confirmed.
- System dependencies: Ruby, WEBrick, Rake, Minitest, Vulkan loader/headers, shaderc/glslc, SPIR-V Tools, compiler and OpenMP. Not bundled by source-only release.
- Target GGUF, PLE shard and optional drafter have separate model licenses; users obtain independently. No weights, third-party binary artifacts or UI assets distributed in initial source-only beta.

Record actual git submodule status --recursive, license paths and hashes in release evidence. This inventory is not a completed legal audit. Source release links to the tagged sanitized snapshot and pinned submodules; a GitHub auto-generated archive alone does not contain the submodule contents. Clone the tagged commit recursively.

### Verified root notices at pinned gitlinks (2026-12-14)

| Dependency | Exact gitlink | Root LICENSE | Git blob |
|---|---|---|---|
| llama.cpp | 7258196bf3df9cd7d78e8a00111f5412cf8c55da | [MIT](https://github.com/ggml-org/llama.cpp/blob/7258196bf3df9cd7d78e8a00111f5412cf8c55da/LICENSE) | e7dca554bcb802f98408383a864404e3aa4eacca |
| qwen4-langfix | 437916421358627f2f0c8b4d43002bdb8feaa6a9 | [Apache-2.0](https://github.com/yi-sudo/qwen4-langfix/blob/437916421358627f2f0c8b4d43002bdb8feaa6a9/LICENSE) | 57bc88a15a0ee8266c259b2667e64608d3f7e292 |

Both gitlinks and LICENSE contents were read at these exact revisions. Keep dependencies as separate submodules; no redistribution of their compiled artifacts, model weights, or downloaded UI in the initial source-only beta. Nested notices and specific LangFix weight terms still require inspection if redistribution is proposed.

The pinned llama.cpp tree also retains `licenses/LICENSE-jsonhpp` (MIT), `vendor/cpp-httplib/LICENSE` (MIT), `vendor/hash/rotate-bits/LICENSE.md` (MIT), `vendor/hash/sha256/LICENSE` (public-domain declaration), and `vendor/hash/xxhash/LICENSE` (BSD-2-Clause), among other component notices. These are not an exhaustive dependency or legal review; retain the notices in the pinned submodule and review applicable terms before distributing additional artifacts. The LangFix repository license alone does not establish checkpoint redistribution rights.


## Automated local gate driver inputs

Set CITRON_MODEL, CITRON_GPU, CITRON_DRM_CARD, CITRON_PROMPT_16K, CITRON_PROMPT_32K, CITRON_PROMPT_64K and CITRON_PROMPT_22K. Use synthetic raw fixtures sized by the actual tokenizer; each near-limit fixture must be within 2048 tokens of its configured capacity while leaving 256 output tokens. The 22K fixture must leave 4096 output tokens and force sustained generation (early EOS does not pass). Stop other GPU engines; use a dedicated local port and install curl, vulkaninfo and lspci.

    bash diagnostics/beta-acceptance.sh

The driver verifies the exact model hashes, builds/tests, runs sequential matrix and strict emitted-count/VRAM checks, then exercises API/cache/SSE and a minimum 30-minute/50-request soak on 64K. Evidence stays under build/beta-evidence (ignored); review memory trend and actual cancellation metrics. Remaining manual checks: reference logits and stable greedy fixtures, explicit budget rejection/recovery, llama-swap switching, clean install, CI, security and notice review. Never tag merely because this script exits zero.
