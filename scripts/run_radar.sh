#!/usr/bin/env bash
# bash scripts/run_radar.sh setup|all|extract|probe
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work="${RADAR_WORK:-$PWD/work/radar}"
mkdir -p "$work"
work="$(cd "$work" && pwd)"
export TMPDIR="$work/tmp" HF_HOME="$work/huggingface" TORCH_HOME="$work/torch-cache"
mkdir -p "$TMPDIR"
repo="$work/damo-radar"
py="$work/env/bin/python"
radar_rev=0dbf0ece209b77d722588e5e7943014d3db48f7f
study_rev=5f20dcdb023fa96b4a52acda97f1673ce38d9baf
case "${1:-all}" in
 setup)
    export PIP_NO_CACHE_DIR=1
    df -h "$work"
    python3.10 -m venv "$work/env"
    "$py" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
    "$py" -m pip install 'numpy<2' 'pandas<3' scikit-learn==1.7.2 joblib nibabel SimpleITK \
        batchgenerators monai==1.4.0 transformers==4.25.1 'huggingface_hub<1' pyyaml tqdm einops timm==0.4.12 fairscale
    if [[ ! -d "$repo/.git" ]]; then
        git clone https://github.com/alibaba-damo-academy/damo-radar.git "$repo"
    fi
    git -C "$repo" checkout --detach "$radar_rev"
    curl -fLsS --retry 3 "https://raw.githubusercontent.com/yamagishi0824/liver-tumor-ddx-ct-fm/$study_rev/patches/radar_inference_save_organ_features.patch" -o "$work/study.patch"
    (cd "$repo/RADAR_inference" && patch -o "$work/inference_feat.tmp" inference_demo.py < "$work/study.patch")
    mv "$work/inference_feat.tmp" "$repo/RADAR_inference/inference_feat.py"
    "$py" -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download("radar-generalist/RADAR",revision="3861f2d3e004451c77a6d3afc3e66a9c3e00bc60",allow_patterns=["checkpoint_radar_pretrain.pth","bert-base-chinese/*"],local_dir=sys.argv[1])' "$repo/ckpt"
    (cd "$repo/RADAR_inference" && "$py" -c 'import inference_feat,torch;print("RADAR imports OK; CUDA:",torch.cuda.is_available())')
    ;;
 all|extract|probe)
    [[ -x "$py" ]] || { echo "Run: bash scripts/run_radar.sh setup" >&2; exit 1; }
    export MODEL_ROOT="$repo/ckpt" CONFIGS_ROOT="$repo/ckpt"
    # Prevent two jobs from modifying the same result directory.
    flock -n "$work/run.lock" "$py" scripts/radar_probe.py "${1:-all}" --work "$work"
    ;;
 *) echo "Usage: $0 setup|all|extract|probe" >&2; exit 2 ;;
esac
