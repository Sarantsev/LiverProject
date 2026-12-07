#!/usr/bin/env bash
# RADAR_WORK=/data/$USER/liver-radar GPUS="0 1" bash scripts/run_radar_dora.sh
set -euo pipefail
cd "$(dirname "$0")/.."
work="${RADAR_WORK:-/data/$USER/liver-radar}"
work="$(cd "$work" && pwd)"
py="$work/env/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="$work/tmp" HF_HOME="$work/huggingface" TORCH_HOME="$work/torch-cache"
mkdir -p "$TMPDIR"
exec 9>"$work/dora.lock"
flock -n 9 || { echo "A DoRA run is already active"; exit 1; }
read -r -a gpus <<< "${GPUS:-0 1}"
args=(--work "$work" "$@")
df -h "$work"
for gpu in "${gpus[@]}"; do
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -c 'import torch; print("GPU:",torch.cuda.get_device_name(0))'
done
parallel_stage() {
    local stage="$1" failed=0
    local -a pids=()
    for i in "${!gpus[@]}"; do
        echo "===== $stage on GPU ${gpus[i]} ====="
        CUDA_VISIBLE_DEVICES="${gpus[i]}" "$py" scripts/train_radar_dora.py "$stage" "${args[@]}" \
            --worker "$i" --workers "${#gpus[@]}" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    return "$failed"
}
parallel_stage extract
"$py" scripts/train_radar_dora.py prepare "${args[@]}"
parallel_stage train
"$py" scripts/train_radar_dora.py report "${args[@]}"
