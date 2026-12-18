#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" \
  torchrun --master-addr=127.0.0.1 --master-port="${MASTER_PORT:-29643}" --nproc-per-node="${NPROC_PER_NODE:-4}" train.py \
  --config configs/shapenet_uncond.yaml \
  --data-root /project/ricky/shapenet-gaussiancube/shapenet/128 \
  --output-dir output/shapenet_chair \
  --batch-size 4 --grad-accumulation 4 --max-steps 50000 "$@"
