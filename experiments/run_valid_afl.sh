#!/bin/zsh
set -euo pipefail

ROOT=/Users/kaius/Project/AFL_Reproduction
CRANE=/Users/kaius/Project/CraneLab
PY="$ROOT/.venv/bin/python"
RUN="$ROOT/experiments/07_industrial_afl.py"

run_one() {
  local manifest="$1"
  local dataset="$2"
  local backbone="$3"
  local output="$4"
  "$PY" "$RUN" \
    --manifest "$manifest" \
    --dataset-name "$dataset" \
    --backbone "$backbone" \
    --device mps \
    --batch-size 128 \
    --num-clients 5 \
    --partition dirichlet \
    --alpha 0.1 \
    --gamma 1 \
    --seed 7 \
    --output "$output"
}

mkdir -p "$CRANE/results_v2"

run_one "$CRANE/manifests/steelblastqc.csv" steelblastqc deit_small "$CRANE/results_v2/steelblastqc_deit_small.json"
run_one "$CRANE/manifests/steeldefectx.csv" steeldefectx resnet50 "$CRANE/results_v2/steeldefectx_resnet50.json"
run_one "$CRANE/manifests/steeldefectx.csv" steeldefectx deit_small "$CRANE/results_v2/steeldefectx_deit_small.json"

for asset in \
  glass-insulator \
  lightning-rod-suspension \
  polymer-insulator-upper-shackle \
  vari-grip \
  yoke-suspension
do
  manifest="$CRANE/manifests/insplad_${asset}.csv"
  run_one "$manifest" "insplad_${asset}" resnet50 "$CRANE/results_v2/insplad_${asset}_resnet50.json"
  run_one "$manifest" "insplad_${asset}" deit_small "$CRANE/results_v2/insplad_${asset}_deit_small.json"
done
