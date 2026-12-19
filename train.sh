#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}" \
  torchrun --master-addr=127.0.0.1 --master-port="${MASTER_PORT:-29643}" --nproc-per-node="${NPROC_PER_NODE:-1}" train.py \
  --config configs/shapenet_uncond.yaml \
  --data-root /project/ricky/shapenet-gaussiancube/shapenet/128 \
  --output-dir /project2/ricky/outputs/gaussiancube/shapenet_128 \
  --batch-size 256 --grad-accumulation 1 --sample-render --max-steps 500000 "$@"
