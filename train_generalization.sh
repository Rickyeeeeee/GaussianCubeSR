#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

output_prefix="${OUTPUT_PREFIX:-/project2/ricky/outputs/gaussiancube/shapenet_128_generalization}"

./train.sh --max-steps 10000 --image-loss-start 5000 \
  "$@" --train-samples 1 --output-dir "${output_prefix}_1"
# ./train.sh --max-steps 10000 --image-loss-start 5000 \
#   "$@" --train-samples 10 --output-dir "${output_prefix}_10"
# ./train.sh --max-steps 40000 --image-loss-start 20000 \
#   "$@" --train-samples 100 --output-dir "${output_prefix}_100"
# ./train.sh --max-steps 100000 --image-loss-start 50000 \
#   "$@" --train-samples 1000 --output-dir "${output_prefix}_1000"
# ./train.sh --max-steps 200000 --image-loss-start 100000 \
#   "$@" --train-samples -1 --output-dir "${output_prefix}_all"
