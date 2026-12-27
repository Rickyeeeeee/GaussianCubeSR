#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

output_prefix="${OUTPUT_PREFIX:-/project2/ricky/outputs/gaussiancube/shapenet_128_generalization}"
eval_root="${EVAL_OUTPUT_ROOT:-/project2/ricky/outputs/gaussiancube/generalization_eval}"

evaluate() {
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,3}" \
    torchrun --master-addr=127.0.0.1 --master-port="${MASTER_PORT:-29645}" \
    --nproc-per-node="${NPROC_PER_NODE:-2}" evaluation.py \
    "$@" --train-list "${output_prefix}_all/train.txt" --test-list "${output_prefix}_all/test.txt"
}

evaluate "$@" --checkpoint "${output_prefix}_all/checkpoint_200000.pt" \
  --output-dir "$eval_root/all_200000"
evaluate "$@" --checkpoint "${output_prefix}_1000/checkpoint_100000.pt" \
  --output-dir "$eval_root/1000_100000"
evaluate "$@" --checkpoint "${output_prefix}_100/checkpoint_040000.pt" \
  --output-dir "$eval_root/100_040000"
evaluate "$@" --checkpoint "${output_prefix}_10/checkpoint_010000.pt" \
  --output-dir "$eval_root/10_010000"
evaluate "$@" --checkpoint "${output_prefix}_1/checkpoint_010000.pt" \
  --output-dir "$eval_root/1_010000"
