#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
glslc --target-env=vulkan1.3 -O "$here/p8k-int8-wmma-correctness.comp" -o "$build/v0.spv" -DB_COLMAJ=0 -DEPIL=0
glslc --target-env=vulkan1.3 -O "$here/p8k-int8-wmma-correctness.comp" -o "$build/v1.spv" -DB_COLMAJ=1 -DEPIL=0
glslc --target-env=vulkan1.3 -O "$here/p8k-int8-wmma-correctness.comp" -o "$build/v2.spv" -DB_COLMAJ=0 -DEPIL=1
cc -std=c11 -Wall -Wextra -Werror -O2 "$here/p8k-int8-wmma-correctness.c" -lvulkan -o "$build/harness"
exec "$build/harness" "$build/v0.spv" "$build/v1.spv" "$build/v2.spv"