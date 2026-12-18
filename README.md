# LiverProject · Expanded2

Research pipeline for four-phase liver CT. The classifier combines frozen RADAR liver features
with portal-phase radiomics from a 3D nnU-Net tumour mask and a 2 mm expansion of the largest lesion.
Classes are HCC, ICC, Metastasis (CRLM + BCLM) and HH.

| MCT-LTDiag, 516 patients | Accuracy | Macro-F1 | AUC |
|---|---:|---:|---:|
| Global RADAR + PCA + L2 | 79.84% | 79.01% | 0.9363 |
| Expanded2 | 81.78% | 81.27% | 0.9396 |

These exploratory results pool held-out predictions from five folds using fixed OOF masks.
New-case inference averages all five folds. Its performance needs independent evaluation.
Use de-identified research scans. [Dataset](https://doi.org/10.1038/s41597-025-06343-4)
and [RADAR code, weights and licence](https://github.com/alibaba-damo-academy/damo-radar).

## Test on a new case

Use Linux with an NVIDIA GPU, a CUDA 12.1 compatible driver, Python 3.10 with venv, Git,
curl, patch and flock. Run commands from the repository root. Obtain the trusted
`expanded2.tar` and checksum from the training server maintainer (export below).
Setup downloads the pinned RADAR code and weights and installs nnU-Net in a separate environment.
The project-specific heads and nnU-Net weights come from the archive.

```bash
export RADAR_WORK="$PWD/work/radar"
bash scripts/run_expanded2.sh setup
bash scripts/run_expanded2.sh test
# Place expanded2.tar and expanded2.tar.sha256 in the project root.
sha256sum -c expanded2.tar.sha256 && tar -xf expanded2.tar -C "$RADAR_WORK"
CUDA_VISIBLE_DEVICES=0 bash scripts/run_expanded2.sh predict data/case01 predictions/case01
```

Prepare four 3D NIfTI files for one patient in CT Hounsfield units with millimetre geometry.
Use the acquisition orientation and slice axis of MCT-LTDiag (axial volumes).
The folder needs only these files:

```text
data/case01/
  non_contrast.nii.gz
  arterial.nii.gz
  portal.nii.gz
  delayed.nii.gz
```

Choose a fresh output folder per run. It receives five portal tumour masks and
`prediction.json` with the predicted class, mean probabilities, per-fold probabilities
(in the class order above) and mask status. An empty mask uses the global branch for that fold.
RADAR caches features under RADAR_WORK. Keep that directory and predictions private.
The CPU test uses synthetic data and substitutes both GPU models.

## Export once on the training server

Use the original checkout with its manifest, CT paths, cached RADAR vectors, OOF masks,
`local_screen`, `regions_multi` and portal nnU-Net checkpoints. Use the same RADAR environment
as the study. The exporter refits each classification head using saved fold parameters
and checks its probabilities against the saved Expanded2 OOF predictions before publishing
the directory. Use the exact nnU-Net models that produced the portal OOF masks.
Override their location with `export --segmenter /path/to/model_folder` if needed.

```bash
export RADAR_WORK=/data/$USER/liver-radar
bash scripts/run_expanded2.sh export &&
tar -cf "$RADAR_WORK/expanded2.tar" -C "$RADAR_WORK" expanded2 &&
(cd "$RADAR_WORK" && sha256sum expanded2.tar > expanded2.tar.sha256)
```

Distribute only the archive and checksum through an approved channel. The archive contains
the five numerical heads, model metadata, nnU-Net plans, dataset description and five final
checkpoints. Keep the archive outside Git. Set EXPANDED2_BUNDLE to override the model directory.
The export checks the classifiers against cached features. Test the GPU path separately using
a new case.

## Earlier SegVol and Merlin experiments

Fully automatic pipeline: **CT → tumour mask (nnU-Net) → tumour type (pretrained CT encoder + clinical data)**,
evaluated with patient-level 5-fold cross-validation on MCT-LTDiag (516 patients, 4 contrast phases,
5 classes: HCC / ICC / CRLM / BCLM / HH).

Two independent models, combined in a cascade:

| Stage | What | Where |
|-------|------|-------|
| **A** segmentation | nnU-Net v2 `3d_fullres`, portal phase, trained on **our** folds → out-of-fold (OOF) masks | `scripts/export_nnunet.py`, `scripts/run_nnunet.sh` |
| **B** classification | `LiverTumorClassifier` = pretrained backbone (**SegVol ViT + DoRA** or **Merlin I3D-ResNet-152**) → 4-phase attention fusion → head (+ 5 clinical features) | `liver_sppvr/models/`, `scripts/train_cls.py` |
| **C** cascade | OOF mask → ROI + masked pooling → type; metrics + sensitivity to Dice | `scripts/infer_cascade.py` |

The 5 published baselines (H-LSTM, STIC, SDR-Former, LCA-Net, RA-CMFormer) are re-implemented in
`liver_sppvr/baselines/` and trained by the **same** `train_cls.py` on the **same** folds and metrics.

### Why this design
* The classifier's mask source is explicit: `--mask-source none | gt | pred`. `gt` (radiologist's mask)
  is a semi-automatic upper bound; **`pred` (nnU-Net OOF masks) is the headline, fully automatic
  setting**. Masks are never silently taken from GT, and the ROI crop is only ever derived from a
  predicted mask.
* Every patient's predicted mask comes from the nnU-Net fold model that never saw that patient
  (`splits_final.json` is generated from our seed), with the caveat that fixed OOF masks can introduce
  dependence between the outer training and validation sets.
* Train-time mask perturbation (`--mask-noise`) makes the head robust to segmentation errors.
* Only 5 objective clinical variables are fused (sex, age, cirrhosis, hepatitis, chemotherapy);
  radiological descriptors of the tumour are excluded as label leakage. Clinical features are
  z-scored on the training fold only.

### Environments
* `segvol_env` (torch 1.13, monai 0.9, transformers 4.30) — everything in this repo; `requirements-train.txt`,
  created by `scripts/setup_env.sh`. Its location differs per machine: `segvol_env/bin/python` on the GPU box
  (inside the project), `../segvol_env/bin/python` on the dev laptop. `$PY` below = whichever applies.
* `nnunet_env` (torch ≥ 2, `nnunetv2`) — **only** nnU-Net; created by `scripts/run_nnunet.sh setup`.
* Merlin weights are downloaded from HF `stanfordmimi/Merlin`; the image tower is vendored in
  `liver_sppvr/models/merlin.py` (no `merlin-vlm` install needed).

### Quick start (GPU box, `PYTHONPATH=.`)
```bash
# data
python scripts/prepare_mct.py ... && python scripts/build_manifest.py ... -> data/manifest.csv
python scripts/build_clinical.py --meta data/big/meta_info_patient.csv --manifest data/manifest.csv -> data/clinical.csv

# Stage A: segmentation (own venv)
bash scripts/run_nnunet.sh setup && bash scripts/run_nnunet.sh export && bash scripts/run_nnunet.sh plan
bash scripts/run_nnunet.sh train-all          # 5 folds over 2 GPUs
bash scripts/run_nnunet.sh predict-oof && bash scripts/run_nnunet.sh collect   # -> work/segA/oof_masks/pred_masks.csv

# Stage B: classification -- ours, both backbones x three mask sources (same folds)
for BB in segvol merlin; do for MS in gt none pred; do
  python scripts/train_cls.py --config configs/default.yaml --model ours --backbone $BB --mask-source $MS \
    --pred-masks work/segA/oof_masks/pred_masks.csv --clinical-csv data/clinical.csv \
    --kfold 5 --amp --work-dir work/clsB_${BB}_${MS}
done; done
# baselines
python scripts/train_cls.py --config configs/default.yaml --model sdrformer --kfold 5 --amp --resize 32,128,128 --work-dir work/sdrformer

# Stage C: fully automatic end-to-end
python scripts/infer_cascade.py --config configs/default.yaml --cls-dir work/clsB_segvol_pred \
  --pred-masks work/segA/oof_masks/pred_masks.csv --clinical-csv data/clinical.csv --kfold 5 --amp --out work/cascadeC_segvol
```
Every run writes `summary.json` / `summary.csv` (one row per metric: folds, mean, std) and confusion
matrices into its work dir — the rows of the paper's tables.

Prove the folds are identical across pipelines (no model is built):
```bash
python scripts/train_cls.py --config configs/default.yaml --model ours --kfold 5 --dump-splits work/splits_cls.json
bash scripts/run_nnunet.sh export     # writes work/splits_seg.json
diff work/splits_cls.json work/splits_seg.json   # empty = identical
```

### Layout

Four segmentation experiments (portal / triphasic / fourphase nnU-Net and a
paper-inspired ConvNeXt + CSWin dual encoder), setup and full commands:
[segmentation experiments](SEGMENTATION.md).

```
liver_sppvr/
  data/      manifest, dataset (mask_override / roi / mask_noise / clinical), preprocess, augment, clinical
  models/    backbones (interface + SegVol ViT), merlin (vendored I3D-ResNet-152), classifier, multiphase, cls_head, lora
  train/     build, engine, losses (focal-CE + SupCon), splits, metrics
  baselines/ the 5 published architectures under the same input contract
scripts/     prepare_mct, build_manifest, build_clinical | export_nnunet, run_nnunet.sh | train_cls | infer_cascade
configs/default.yaml   tests/   docs/ (references, methods, diary)
```
Tests (CPU, synthetic data): `$PY -m pytest tests -q`.
