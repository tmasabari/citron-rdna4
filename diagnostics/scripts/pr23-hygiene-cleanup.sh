#!/usr/bin/env bash
# pr23-hygiene-cleanup.sh — preview or apply PR #23 root-artifact cleanup and privacy scan.
#
# Dry-run by default. Use --apply to remove the accidental root artifacts listed
# by the v6.2 handoff. The privacy/path scan always runs and exits nonzero on matches.
#
# Usage:
#   bash diagnostics/scripts/pr23-hygiene-cleanup.sh [ROOT] [--apply]
set -euo pipefail

apply=0
root=""
for arg in "$@"; do
  case "$arg" in
    --apply) apply=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      if [ -z "$root" ]; then root="$arg"; else echo "ERROR: unexpected argument: $arg" >&2; exit 2; fi
      ;;
  esac
done
root="${root:-$(pwd)}"
if [ ! -d "$root" ]; then
  echo "ERROR: not a directory: $root" >&2
  exit 2
fi

artifacts=(
  comp.spv
  p8k-vulkan-capabilities.txt
  p8k-int8-full-implementation.patch
  full.diff
  codeonly.diff
)

found=0
for f in "${artifacts[@]}"; do
  if [ -e "$root/$f" ]; then
    found=1
    if [ "$apply" -eq 1 ]; then
      if git -C "$root" ls-files --error-unmatch "$f" >/dev/null 2>&1; then
        echo "WARNING: $f is tracked; removing the working-tree copy only"
      fi
      rm -f -- "$root/$f"
      echo "REMOVED $f"
    else
      echo "WOULD REMOVE $f"
    fi
  fi
done
[ "$found" -eq 0 ] && echo "No stale root artifacts found."

tmp=$(mktemp)
trap 'rm -f -- "$tmp"' EXIT
patterns='(/home/|/Users/|@gmail\.com|@cognizant\.com|\[cite:])'

if git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git -C "$root" grep -nE "$patterns" -- . \
    ':(exclude)diagnostics/scripts/step2_phase2_prefill.sh' \
    ':(exclude)diagnostics/scripts/pr23-hygiene-cleanup.sh' \
    ':!*.gguf' ':!*.spv' ':!*.pdf' >>"$tmp" 2>/dev/null || true
else
  grep -RnE "$patterns" "$root" \
    --exclude='*.gguf' --exclude='*.spv' --exclude='*.pdf' \
    --exclude='step2_phase2_prefill.sh' --exclude='pr23-hygiene-cleanup.sh' \
    --exclude-dir=.git >>"$tmp" 2>/dev/null || true
fi

for f in "${artifacts[@]}"; do
  [ -e "$root/$f" ] && grep -nE "$patterns" "$root/$f" >>"$tmp" 2>/dev/null || true
done

if [ -s "$tmp" ]; then
  echo "Privacy/path matches found:"
  cat "$tmp"
  exit 1
fi
echo "Privacy/path scan CLEAN"