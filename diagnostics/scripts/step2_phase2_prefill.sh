#!/usr/bin/env bash
# Step 2 (Phase 2 dense INT8 prefill) static gate.
#
# Replaces the ad-hoc checks from the original Step 2 proposal with the
# repo-conformant equivalents: the dense INT8 kernel is validated with the
# production build flags, the policy lives in lib/citron/prefill_policy.rb
# (single owner; no duplicate C policy), and unit tests run through the
# portable minitest suite. No GPU work happens here: physical RX 9070
# validation remains diagnostics/p8k-rx9070-validate.sh, a separate step.
set -euo pipefail

REPO_ROOT="${1:-.}"
cd "$REPO_ROOT"
mkdir -p build

fail=0

# 1. Shader compile + validation with the production flags (shaders.mk).
if command -v glslc >/dev/null 2>&1; then
  glslc --target-env=vulkan1.3 -O shaders/qwen4_dense_int8_coop.comp -o build/qwen4_dense_int8_coop.spv
  if command -v spirv-val >/dev/null 2>&1; then
    spirv-val --target-env vulkan1.3 build/qwen4_dense_int8_coop.spv
  else
    echo "spirv-val not found; skipping SPIR-V validation" >&2
  fi
else
  echo "glslc not found; shader compile skipped" >&2
  fail=1
fi

# 2. Policy unit tests (portable; no native extension needed).
ruby test/prefill_int8_test.rb
ruby test/prefill_policy_test.rb

# 3. Hygiene: no personal absolute paths or email addresses in the new sources.
if grep -rnE '(/home/|/Users/|@[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})' \
    shaders/qwen4_dense_int8_coop.comp lib/citron/prefill_policy.rb \
    lib/citron/qwen4.rb test/prefill_int8_test.rb; then
  echo "hygiene grep found personal paths or emails" >&2
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  echo "Step 2 static checks FAILED" >&2
  exit 1
fi
echo "Step 2 static checks PASSED (physical RX 9070 validation still required)."