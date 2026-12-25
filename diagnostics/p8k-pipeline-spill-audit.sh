#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/.." && pwd)
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT

cd "$repo"
make -f ext/citron/shaders.mk \
  build/qwen4_routed_int8_coop.spv \
  build/qwen4_dense_int8_coop.spv \
  build/qwen4_routed_wmma.spv \
  build/qwen4_dense_wmma.spv

gcc -std=c11 -O2 -Wall -Wextra -Werror -Isrc \
  "$here/p8k-pipeline-spill-audit.c" src/vulkan/pipeline_spill_check.c \
  -lvulkan -o "$build/spill_audit"

"$build/spill_audit" --self-test-host
exec "$build/spill_audit" \
  build/qwen4_routed_int8_coop.spv \
  build/qwen4_dense_int8_coop.spv \
  build/qwen4_routed_wmma.spv \
  build/qwen4_dense_wmma.spv
