#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
cc -std=c11 -Wall -Wextra -Werror -O2 "$here/p8k-matrix-capabilities.c" -lvulkan -o "$build/probe"
"$build/probe"
