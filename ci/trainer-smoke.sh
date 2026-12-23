#!/bin/bash
# Runs the frozen trainer on a tiny dataset with the network cut off from the Hugging Face hub: 1 epoch at size 160, then checks the files.
#   trainer-smoke.sh <camos_trainer executable> <dataset folder>
set -euo pipefail
bin="$1"; ds="$2"; out="$(mktemp -d)"; trap 'rm -rf "$out"' EXIT
"$bin" --version
HF_ENDPOINT=http://127.0.0.1:9 "$bin" train --dataset "$ds" --out "$out" --epochs 1 --batch 4 --size 160 --threads 2 > "$out/events.jsonl"
tail -1 "$out/events.jsonl"
grep -q '"event": *"done"' "$out/events.jsonl"
for f in model.onnx model.json metrics.json progress.json; do [ -s "$out/$f" ] || { echo "missing $f" >&2; exit 1; }; done
grep -q '"base": *"PekingU/rtdetr_r18vd"' "$out/model.json"
echo "trainer smoke test passed"
