#!/usr/bin/env bash
# p8k-dense-bisect.sh — per-format dense INT8 long-context bisection on RX 9070.
#
# Runs q8_0, IQ4_XS, and Q4_K+Q5_K dense-only (routed INT8 off) against the
# validated model and prints a pass/fail matrix. Dense INT8 remains experimental;
# FP16 stays the production default.
#
# Usage:
#   MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
#     bash diagnostics/scripts/p8k-dense-bisect.sh
#
# Environment:
#   MODEL    (required) validated GGUF path
#   REPS     cold-prefill repetitions per context (default 3, minimum 3)
#   CTX      context size (default 32768)
#   BATCH    prefill batch (default 4096)
#   OUT_DIR  result root (default /tmp/p8k-dense-bisect)
set -uo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../.." && pwd)

MODEL="${MODEL:-}"
if [ -z "$MODEL" ]; then
  echo "ERROR: set MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-*.gguf" >&2
  exit 2
fi
if [ ! -f "$MODEL" ]; then
  echo "ERROR: model not found: $MODEL" >&2
  exit 2
fi

REPS="${REPS:-3}"
CTX="${CTX:-32768}"
BATCH="${BATCH:-4096}"
ROOT="${OUT_DIR:-/tmp/p8k-dense-bisect}"
mkdir -p "$ROOT"

run_case() {
  local name="$1"
  local formats="$2"
  local dir="$ROOT/$name"
  local rc=0
  local exact="false"
  local i8_ok="false"
  local fp_ok="false"
  local selected="0"
  local result="INVALID"

  mkdir -p "$dir"
  echo "=== $name: DENSE_FORMATS=$formats ==="

  MODEL="$MODEL" \
  CTX="$CTX" BATCH="$BATCH" REPS="$REPS" \
  RUN_ROUTED_INT8=0 \
  RUN_DENSE_INT8=1 \
  DENSE_SYMMETRIC_ONLY=0 \
  CITRON_RDNA4_PREFILL_INT8_DENSE_FORMATS="$formats" \
  OUT_DIR="$dir" \
  bash "$repo/diagnostics/p8k-rx9070-validate.sh" >"$dir/run.log" 2>&1 || rc=$?

  if [ -f "$dir/summary.json" ]; then
    read -r exact i8_ok fp_ok selected < <(python3 - "$dir/summary.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
gates = d.get("gates", {})
print(
    str(gates.get("long_context_exact_match", False)).lower(),
    str(gates.get("int8_output_not_degenerate", False)).lower(),
    str(gates.get("fp16_output_not_degenerate", False)).lower(),
    d.get("int8_selected_count", 0),
)
PY
    )
  fi

  if [ "${selected:-0}" -le 0 ]; then
    result="INVALID"
  elif [ "$exact" = "true" ] && [ "$i8_ok" = "true" ] && [ "$fp_ok" = "true" ]; then
    result="PASS"
  elif [ "$i8_ok" = "true" ] && [ "$fp_ok" = "true" ]; then
    result="DIFF"
  else
    result="FAIL"
  fi

  printf '%-10s %-14s %-8s long_exact=%-5s int8_ok=%-5s fp16_ok=%-5s selected=%s rc=%s\n' \
    "$name" "$formats" "$result" "$exact" "$i8_ok" "$fp_ok" "$selected" "$rc"
  printf '  log: %s/run.log\n  summary: %s/summary.json\n' "$dir" "$dir"
  CASE_ROWS+=("$name|$formats|$result|$exact|$i8_ok|$fp_ok|$selected|$rc")
}

CASE_ROWS=()
run_case q8_0 "q8_0"
run_case iq4_xs "iq4_xs"
run_case q4k_q5k "q4_k,q5_k"
run_case symmetric "symmetric"

printf '\n%-10s %-14s %-8s %-12s %-12s %-12s %s\n' CASE FORMATS RESULT LONG_EXACT INT8_OK FP16_OK SELECTED
for row in "${CASE_ROWS[@]}"; do
  IFS='|' read -r name formats result exact i8_ok fp_ok selected rc <<<"$row"
  printf '%-10s %-14s %-8s %-12s %-12s %-12s %s\n' \
    "$name" "$formats" "$result" "$exact" "$i8_ok" "$fp_ok" "$selected"
done

if printf '%s\n' "${CASE_ROWS[@]}" | grep -qE '\|(FAIL|INVALID)\|'; then
  exit 1
fi
if printf '%s\n' "${CASE_ROWS[@]}" | grep -q '|DIFF|'; then
  echo "NOTE: at least one case is coherent but not exact (DIFF); investigate if exact match is required."
fi
exit 0