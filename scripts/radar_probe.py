"""Frozen RADAR liver-query features and nested linear probes on LiverProject folds."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from liver_sppvr.train.metrics import cls_metrics, write_summary
from liver_sppvr.train.splits import dump_splits, labels_from_manifest, make_kfold_splits, merged_class_names

PHASES = ("non_contrast", "arterial", "portal", "delayed")
MERGE = {"BCLM": "Metastasis", "CRLM": "Metastasis"}


def inputs(man, names):
    if man[["patient_id", "phase", "tumor_type", "image_path"]].isna().any().any():
        raise ValueError("Incomplete manifest row")
    if not set(man.tumor_type) == set(names) or man.groupby("patient_id").tumor_type.nunique().max() != 1:
        raise ValueError("Expected one consistent original tumor type per patient")
    paths = man.pivot(index="patient_id", columns="phase", values="image_path").reindex(columns=PHASES)
    if paths.isna().any().any():
        raise ValueError("Every patient must have exactly one image in each of the four phases")
    return paths


def cache_path(work, pid, phase, source):
    stat = source.stat()
    signature = json.dumps(["radar-query-las-v1", pid, phase, str(source), stat.st_size, stat.st_mtime_ns])
    return work / "features" / (hashlib.sha256(signature.encode()).hexdigest() + ".npy")


def extract(paths, work):
    import nibabel as nib
    import torch

    folder = work / "damo-radar/RADAR_inference"
    sys.path.insert(0, str(folder))
    import inference_feat as radar

    if not torch.cuda.is_available():
        raise RuntimeError("RADAR extraction requires CUDA")
    target = nib.orientations.axcodes2ornt(("L", "A", "S"))
    (work / "features").mkdir(exist_ok=True)
    original = Path.cwd()
    model = None
    try:
        for phase in PHASES:
            pending = []
            for pid, path in paths[phase].items():
                source = (original / path).resolve()
                dest = cache_path(work, pid, phase, source)
                if not dest.exists():
                    pending.append((source, dest))
            print(f"{phase}: {len(pending)} of {len(paths)} scans to extract", flush=True)
            if not pending:
                continue
            os.chdir(folder)  # upstream reads ../ckpt/infer_text_embedding_radar.pt
            if model is None:
                model = radar.initialize()
            for start in range(0, len(pending), 8):
                batch = pending[start:start + 8]
                with tempfile.TemporaryDirectory(dir=work) as tmp:
                    scans = Path(tmp) / "scans"
                    scans.mkdir()
                    for j, (source, _) in enumerate(batch):
                        img = nib.load(source)
                        orient = nib.orientations.ornt_transform(nib.orientations.io_orientation(img.affine), target)
                        nib.save(img.as_reoriented(orient), scans / f"{j}.nii.gz")
                    radar.inference(model, str(scans), tmp, phase)
                    records = torch.load(Path(tmp) / f"RADAR_organ_feats_{phase}.pt",
                                         map_location="cpu", weights_only=False)
                    for j, (source, dest) in enumerate(batch):
                        liver = records.get(f"{j}.nii.gz", {}).get("肝", {})
                        vec = np.asarray(liver.get("query"), dtype=np.float32)
                        if vec.shape != (256,) or not np.isfinite(vec).all():
                            raise ValueError(f"Missing/invalid RADAR liver query: {source}")
                        staged = Path(tmp) / "vector.npy"
                        np.save(staged, vec)
                        staged.replace(dest)
                print(f"{phase}: {start+len(batch)}/{len(pending)} newly extracted", flush=True)
    finally:
        os.chdir(original)


def probe(x, man, cfg, out):
    names = cfg["classifier"]["class_names"]
    classes = merged_class_names(names, MERGE)
    labels = labels_from_manifest(man, names)
    folds = make_kfold_splits(labels, k=5, seed=cfg["project"]["seed"])
    out.mkdir(exist_ok=True, parents=True)
    dump_splits(folds, out / "splits.json")
    y = pd.Series(labels)
    rows, scores = [], []
    for i, (train, val) in enumerate(folds):
        search = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                              {"logisticregression__C": np.logspace(-4, 1, 11)}, cv=5,
                              scoring="balanced_accuracy", error_score="raise")
        search.fit(x.loc[train], y.loc[train])
        raw = search.predict_proba(x.loc[val])
        prob = np.zeros((len(val), len(classes)))
        for j, idx in enumerate(search.best_estimator_.classes_):
            name = names[idx]
            prob[:, classes.index(MERGE.get(name, name))] += raw[:, j]
        true = [classes.index(MERGE.get(names[labels[p]], names[labels[p]])) for p in val]
        pred = prob.argmax(axis=1)
        fold_scores = cls_metrics(true, pred, prob, len(classes))
        scores.append(dict(fold=i, **fold_scores))
        joblib.dump(dict(model=search.best_estimator_, original_classes=names, classes=classes,
                         merge=MERGE), out / f"fold{i}.joblib")
        for pid, yt, yp, pr in zip(val, true, pred, prob):
            rows.append(dict(patient_id=pid, fold=i, true=classes[yt], pred=classes[yp],
                             **dict(zip(["p_" + c for c in classes], pr))))
        print(f"{out.name} fold {i}: C={search.best_params_}, macro-F1={fold_scores['macro_f1']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "per_patient.csv", index=False)
    write_summary(scores, str(out), "RADAR " + out.name, len(folds), classes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["extract", "probe", "all"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    man = pd.read_csv(cfg["data"]["manifest"], dtype={"patient_id": str})
    paths = inputs(man, cfg["classifier"]["class_names"])
    work = args.work.resolve()
    if args.stage != "probe":
        extract(paths, work)
    if args.stage != "extract":
        features = []
        for phase in PHASES:
            vectors = [np.load(cache_path(work, pid, phase, Path(path).resolve()))
                       for pid, path in paths[phase].items()]
            features.append(np.stack(vectors))
        probe(pd.DataFrame(features[2], index=paths.index), man, cfg, work / "portal")
        probe(pd.DataFrame(np.hstack(features), index=paths.index), man, cfg, work / "fourphase")


if __name__ == "__main__":
    main()
