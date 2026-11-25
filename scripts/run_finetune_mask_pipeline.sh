#!/usr/bin/env bash
# Fine-tune the existing portal fold models, then compare binary mask sources in SegVol.
# Run on the GPU server after the original Dataset501 portal experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 nnUNet_compile=false
dataset=Dataset501_MCTLiver
trainer=nnUNetTrainer_250epochs
model="$dataset/${trainer}__nnUNetPlans__3d_fullres"
export nnUNet_raw="${nnUNet_raw:-$PWD/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$PWD/nnUNet_preprocessed}"
source_models="${nnUNet_results:-$PWD/nnUNet_results}/$model"
run="${RUN_DIR:-$PWD/work/portal_finetune_masks}"
mkdir -p "$run"
run="$(cd "$run" && pwd)"
export nnUNet_results="$run/nnUNet_results"
raw="$nnUNet_raw/$dataset"
pre="$nnUNet_preprocessed/$dataset"
nn="$PWD/nnunet_env/bin"
cls="$PWD/segvol_env/bin/python"
shared=(--config configs/default.yaml --model ours --backbone segvol --fusion diff
        --pool masked_std --class-merge Metastasis=CRLM,BCLM --kfold 5
        --batch-size 2 --num-workers 8 --amp --supcon 0.2)
ready="${READY_MASKS_CSV:-work/segA/oof_masks/pred_masks.csv}"
classifier=work/K_4cls_imgonly_meanstd
folds=(0 1 2 3 4)
for i in "${folds[@]}"; do
    [[ -s "$classifier/fold$i/best.pth" ]] || { echo "Missing K fold $i" >&2; exit 1; }
    [[ -s "$source_models/fold_$i/checkpoint_final.pth" ]] || {
        echo "Missing source checkpoint for fold $i in $source_models" >&2; exit 1; }
done

"$cls" scripts/train_cls.py "${shared[@]}" --dump-splits "$run/cls_splits.json"
"$nn/python" - "$run/cls_splits.json" "$pre/splits_final.json" "$raw/pid_map.csv" "$ready" <<'PY'
import csv, json, sys
from pathlib import Path
cls_path, seg_path, mapping, ready = sys.argv[1:]
cls, seg = [json.loads(Path(p).read_text()) for p in (cls_path, seg_path)]
with open(mapping) as f:
    ids = {r['case_id']: r['patient_id'] for r in csv.DictReader(f)}
if len(cls) != 5 or len(seg) != 5 or any(
    set(c[key]) != {ids[x] for x in s[key]}
    for c, s in zip(cls, seg) for key in ('train', 'val')
):
    raise ValueError("Dataset501 folds differ from classifier folds")
if ready:
    expected = {pid: i for i, fold in enumerate(cls) for pid in fold['val']}
    with open(ready) as f:
        rows = list(csv.DictReader(f))
    if (len(rows) != len(expected) or
        {r['patient_id']: int(r['fold']) for r in rows} != expected or
        any(not Path(r['pred_mask_path']).is_file() for r in rows)):
        raise ValueError("Ready OOF masks must cover the same patients and folds")
PY

mkdir -p "$run/oof"
for i in "${folds[@]}"; do
    dest="$nnUNet_results/$model/fold_$i"
    echo "===== portal fine-tune / fold $i ====="
    if [[ ! -s "$dest/checkpoint_final.pth" ]]; then
        init=(-pretrained_weights "$source_models/fold_$i/checkpoint_final.pth")
        if [[ -s "$dest/checkpoint_latest.pth" || -s "$dest/checkpoint_best.pth" ]]; then
            init=(--c)
        fi
        "$nn/nnUNetv2_train" "$dataset" 3d_fullres "$i" -tr "$trainer" "${init[@]}"
    fi
    # nnU-Net already exports native-resolution OOF masks during final validation.
    if [[ ! -s "$dest/validation/summary.json" ]]; then
        "$nn/nnUNetv2_train" "$dataset" 3d_fullres "$i" -tr "$trainer" --val
    fi
    link="$run/oof/fold$i"
    if [[ ! -L "$link" ]]; then
        ln -s "$dest/validation" "$link"
    fi
    [[ "$(readlink "$link")" == "$dest/validation" ]] || { echo "Unexpected OOF path: $link" >&2; exit 1; }
done

echo "===== collect binary OOF masks ====="
"$nn/python" scripts/export_nnunet.py --config configs/default.yaml --collect \
    --out "$raw" --preprocessed-dir "$pre" --pred-dir "$run/oof" --work-dir "$run/seg"

evaluate_masks() {
    echo "===== fixed K / $1 ====="
    "$cls" scripts/infer_cascade.py --config configs/default.yaml --cls-dir "$classifier" \
        --pred-masks "$2" --kfold 5 --amp --out "$run/$1"
}
evaluate_masks ready "$ready"
evaluate_masks finetuned "$run/seg/oof_masks/pred_masks.csv"
"$cls" scripts/compare_mask_predictions.py "$run/ready/per_patient.csv" \
    "$run/finetuned/per_patient.csv" "$run/paired.csv"
head -n 20 "$run/ready/summary.csv" "$run/finetuned/summary.csv"
