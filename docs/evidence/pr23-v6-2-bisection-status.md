# PR #23 v6.2 Bisection Status — 2026-12-25

## Scope

v6.2 adds a per-format dense INT8 allowlist so the real-model long-context
blocker can be bisected one format at a time, plus a one-command bisection
runner and a dry-run-by-default PR #23 cleanup/privacy check. Dense INT8 stays
experimental; FP16 remains the production default.

## Host-side verification

- v6.1 Step 4 spill audit on RX 9070: 4/4 shaders PASS, zero spills/scratch.
- v6.1 live dense-only symmetric A/B: 8K/16K long-context exact-match false;
  the runner exits 1. The symmetric subset still fails, so Q4_K/Q5_K is not
  proven to be the whole blocker.
- v6.2 policy allowlist tests: Ruby Minitest 55 runs / 452 assertions, 0 failures.
- `bash -n` on `p8k-dense-bisect.sh` and `pr23-hygiene-cleanup.sh`: PASS.
- `pr23-hygiene-cleanup.sh .` dry-run: three stale root artifacts would be
  removed; privacy/path scan CLEAN. The scan excludes its own regex-bearing
  diagnostic script and the historical step-2 script to avoid self-matches.

## Live bisection

Command:

```bash
MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  bash diagnostics/scripts/p8k-dense-bisect.sh
```

Each case runs dense-only (`RUN_ROUTED_INT8=0`, `RUN_DENSE_INT8=1`) at 32K/4096
with 8K/16K prompts and the v6.1 exact-match gate. Results are recorded per case
under `/tmp/p8k-dense-bisect/<case>/`.

| Case | Formats | Result | Long exact | INT8 selected |
|---|---|---|---|---|
| q8_0 | q8_0 | DIFF | false | 52 |
| iq4_xs | iq4_xs | DIFF | false | 36 |
| q4k_q5k | q4_k,q5_k | FAIL | false | 80 |
| symmetric | symmetric | DIFF | false | 88 |

`DIFF` means both outputs passed the runner's non-degenerate heuristic but did not
match FP16 exactly; inspect the recorded text before treating it as a pass.
Raw observations: q8_0 8K repeated the "Summarize the topic" phrase and 16K was
coherent; iq4_xs 8K repeated character-count phrases and 16K was short gibberish.
`q4k_q5k` emitted `!` repeated at both 8K and 16K while FP16 was coherent, so
the asymmetric Q4_K/Q5_K path is the reproducible catastrophic blocker. The
`symmetric` [8,23] case is DIFF (88 selected), so the v6.1 symmetric-only
incoherence was not reproduced by the v6.2 allowlist; the v6.1 claim that
Q4_K/Q5_K is 100% of the blocker is not fully supported.

## Interpretation

- `q4k_q5k` fails with `!` repeated at 8K/16K: the asymmetric Q4_K/Q5_K path
  is the reproducible catastrophic blocker in this bisection.
- `q8_0`, `iq4_xs`, and `symmetric` are DIFF: they are non-degenerate by the
  runner heuristic but not exact; q8_0 8K repeats a phrase, iq4_xs 8K repeats
  character-count phrases and 16K is short gibberish. These are secondary
  coherence/repetition risks, not the `!` failure in this run.
- The v6.1 claim that Q4_K/Q5_K is 100% of the blocker is not fully supported:
  q4k_q5k reproduces the `!` failure, but q8_0/iq4_xs/symmetric show
  non-exact/coherence differences, and the v6.1 symmetric-only incoherence was
  not reproduced by the v6.2 symmetric allowlist (DIFF). The next step is to
  fix q4k_q5k, then retest symmetric/all and investigate the iq4_xs 16K and
  q8_0 8K repetition separately.
- A case with `int8_selected=0` is invalid, not a pass: the allowlist did not
  match any dense tensor in the model.

## Safety / status

Dense INT8 remains disabled by default. No beta gate is closed by this
bisection. The next step after a result is a focused fix or a workspace/dispatch
inspection for the failing format, then a re-run of the same bisection.

## Not included

Native runtime wiring in `ext/citron/CMakeLists.txt`, `ext/citron/bindings.c`,
and `lib/citron/dflash2.rb` was intentionally left out of v6.2; attach those
files if a follow-up patch should wire Steps 1, 3, and 4 into `citron_native`.