#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
model=${1:-"$HOME/models/Qwen3-8B"}
if [[ -n "${2:-}" ]]; then
    out="$2"
    mkdir -p "$out"
else
    mkdir -p results
    out=$(mktemp -d results/run-XXXXXXXX)
fi
printf 'Results: %s\n' "$out"
for stage in v0 v1 v2 v3 v4; do
    python bench.py "$stage" --model "$model" --output "$out/$stage.jsonl"
done
for stage in v3 v4; do
    python bench.py "$stage" --model "$model" --cg --output "$out/$stage-cg.jsonl"
done
