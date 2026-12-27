#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,3}" \
  torchrun --master-addr=127.0.0.1 --master-port="${MASTER_PORT:-29643}" --nproc-per-node="${NPROC_PER_NODE:-2}" train.py \
  --config configs/shapenet_uncond.yaml \
  --data-root /tmp1/ricky/shapenet-gaussiancube/shapenet/128 \
  --image-root /tmp1/ricky/shapenet-sr-data/shapenet/128/colmap \
  --output-dir /project2/ricky/outputs/gaussiancube/shapenet_128_render \
  --batch-size 128 --grad-accumulation 1 --sample-render "$@"
