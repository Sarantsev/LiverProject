#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work="${RADAR_WORK:-/data/$USER/liver-radar}"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TMPDIR="$work/tmp" HF_HOME="$work/huggingface" TORCH_HOME="$work/torch-cache"
mkdir -p "$TMPDIR"
df -h "$work"
"$work/env/bin/python" -c 'import torch; print("GPU:", torch.cuda.get_device_name(0))'
exec flock -n -E 75 "$work/last_block_refit.lock" "$work/env/bin/python" -u \
    scripts/refit_radar_last_block.py --work "$work" "$@"
