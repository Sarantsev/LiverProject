#!/usr/bin/env bash
# Run from the repository root on the GPU server.
set -euo pipefail
export PYTHONPATH=.
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export nnUNet_raw="${nnUNet_raw:-$PWD/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$PWD/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$PWD/nnUNet_results}"
dataset=Dataset501_MCTLiver
vectors=work/K_decoder_features
masks=work/segA/oof_masks/pred_masks.csv
case "${1:-all}" in
  extract|all)
    for fold in 0 1 2 3 4; do
      nnunet_env/bin/python scripts/extract_decoder_features.py --fold "$fold" \
        --model-dir "$nnUNet_results/$dataset/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres" \
        --raw "$nnUNet_raw/$dataset" --splits "$nnUNet_preprocessed/$dataset/splits_final.json" \
        --pred-masks "$masks" --out "$vectors"
    done ;;
  train) ;;
  *) echo "Usage: $0 [all|extract|train]" >&2; exit 2 ;;
esac
if [[ "${1:-all}" != extract ]]; then
  segvol_env/bin/python scripts/train_cls.py --config configs/default.yaml --model ours \
    --backbone segvol --fusion diff --pool masked_std --class-merge Metastasis=CRLM,BCLM \
    --mask-source pred --roi pred --pred-masks "$masks" --decoder-features "$vectors" \
    --kfold 5 --batch-size 2 --num-workers 8 --amp --supcon 0.2 --work-dir work/K_decoder
fi
