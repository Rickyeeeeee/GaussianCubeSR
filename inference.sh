#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  torchrun --master-addr=127.0.0.1 --master-port="${MASTER_PORT:-29644}" --nproc-per-node="${NPROC_PER_NODE:-1}" inference.py \
  --checkpoint output/shapenet_chair/checkpoint_045000.pt \
  --output-dir output/shapenet_chair/samples_45000 \
  --num-samples 10 --sampling-steps 300 --export-ply --render --views 10 --seed 42 "$@"
