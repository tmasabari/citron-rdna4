#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/.." && pwd)
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT

cd "$repo"
glslc --target-env=vulkan1.3 -O -Ishaders shaders/qwen4_dense_int8_coop.comp -o "$build/qwen4_dense_int8_coop.spv"
spirv-val --target-env vulkan1.3 "$build/qwen4_dense_int8_coop.spv"
gcc -std=c11 -O2 -Wall -Wextra -Werror "$here/p8k-dense-int8-equivalence.c" -lvulkan -lm -o "$build/dense_equiv"
"$build/dense_equiv" --self-test-cpu
exec "$build/dense_equiv" "$build/qwen4_dense_int8_coop.spv"
