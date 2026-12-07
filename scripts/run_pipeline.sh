#!/usr/bin/env bash
# Full pipeline, one stage after the other. Every stage can also be run on its own.
#   bash scripts/run_pipeline.sh                       # full run (Kaggle T4: several hours)
#   bash scripts/run_pipeline.sh configs/smoke.yaml    # CPU smoke test, a few minutes, meaningless numbers
set -euo pipefail
CFG="${1:-configs/default.yaml}"
run() { echo; echo "=== $* ==="; python -m "$@" --config "$CFG"; }

run posttrain.evaluate --model base
[ "$CFG" = "configs/default.yaml" ] && run posttrain.evaluate --model instruct
run posttrain.sft
run posttrain.evaluate --model sft
run posttrain.pairs
run posttrain.dpo
run posttrain.evaluate --model dpo
run posttrain.grpo
run posttrain.evaluate --model grpo
python -m posttrain.grpo --config "$CFG" --set grpo.start_from=sft     # ablation: GRPO without DPO
run posttrain.evaluate --model grpo_from_sft
run posttrain.forgetting
run posttrain.report
