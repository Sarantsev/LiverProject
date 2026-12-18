"""Export verified Expanded2 folds or predict one previously unseen four-phase CT."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import radar_probe as radar
import train_radar_regions as regions
from train_radar_regions import local, rr

FOLDS = range(5)
MODEL = f"{local.TRAINER}__nnUNetPlans__3d_fullres"


def fit_head(portal, diff, matrices, cfg, y, train):
    """Store only numerical inference parameters. Expanded2 overrides Local when available."""
    scale = StandardScaler().fit(portal[train])
    model = LogisticRegression(C=cfg["C"], max_iter=3000).fit(scale.transform(portal[train]), y[train])
    if not np.array_equal(model.classes_, np.arange(4)):
        raise ValueError("Expected four classes in training fold")
    state = dict(mean=scale.mean_, std=scale.scale_, coef=model.coef_.T, bias=model.intercept_)
    base = model.decision_function(scale.transform(portal[train]))
    x = diff[train].reshape(len(train), -1)
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    pca = PCA(n_components=int(cfg["rank"]), svd_solver="full").fit(z)
    pc = pca.transform(z)
    weight = rr.residual(pc, base, y[train], (cfg["phase_l2"],))
    state.update(dmean=scaler.mean_, dstd=scaler.scale_, center=pca.mean_,
                 components=pca.components_, phase=weight)
    scores = base + pc @ weight
    for name, matrix in zip(("local", "expanded"), matrices):
        data = matrix[train]
        valid = np.isfinite(data).all(axis=1)
        scaler = StandardScaler().fit(data[valid])
        z = scaler.transform(data[valid]).clip(-5, 5)
        state[name+"_mean"] = scaler.mean_
        state[name+"_std"] = scaler.scale_
        state[name+"_weight"] = rr.residual(z, scores[valid], y[train][valid], (cfg[name+"_l2"],))
    return state


def predict_head(state, portal, diff, matrices):
    z = (portal - state["mean"]) / state["std"]
    d = (diff.reshape(len(portal), -1) - state["dmean"]) / state["dstd"]
    pc = (d - state["center"]) @ state["components"].T
    base = z @ state["coef"] + state["bias"] + pc @ state["phase"]
    scores = base.copy()
    for name, data in zip(("local", "expanded"), matrices):
        valid = np.isfinite(data).all(axis=1)
        z = (data[valid] - state[name+"_mean"]) / state[name+"_std"]
        scores[valid] = base[valid] + z.clip(-5, 5) @ state[name+"_weight"]
    return softmax(scores, axis=1)


def export(args):
    from train_radar_spatial import inputs

    args.out = args.bundle
    _, _, ids, classes, folds, y, portal, diff, matrices, settings, ref = inputs(args)
    if args.bundle.exists():
        raise FileExistsError(f"Choose a new bundle directory: {args.bundle}")
    args.bundle.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.bundle.parent) as tmp:
        stage = Path(tmp)/"expanded2"
        segmenter = stage/"segmenter"
        segmenter.mkdir(parents=True)
        for filename in ("dataset.json", "plans.json"):
            shutil.copyfile(args.segmenter/filename, segmenter/filename)
        for f in FOLDS:
            train = np.flatnonzero(folds != f)
            val = folds == f
            state = fit_head(portal, diff, matrices, settings[f], y, train)
            head = stage/f"head_{f}.npz"
            np.savez_compressed(head, **state)
            with np.load(head, allow_pickle=False) as saved:
                p = predict_head(saved, portal[val], diff[val], [m[val] for m in matrices])
            np.testing.assert_allclose(p, ref[val], atol=1e-5, rtol=1e-5)
            checkpoint = Path(f"fold_{f}")/"checkpoint_final.pth"
            (segmenter/checkpoint).parent.mkdir()
            shutil.copyfile(args.segmenter/checkpoint, segmenter/checkpoint)
            print(f"Verified classifier fold {f}, {val.sum()} cases", flush=True)
        metadata = dict(version=1, classes=classes, phases=radar.PHASES, patients=len(ids))
        (stage/"model.json").write_text(json.dumps(metadata, indent=2))
        stage.rename(args.bundle)
    print("Exported", args.bundle)


def local_inputs(image, mask):
    lesion = local.radiomics(image, mask)
    stats, qc = regions.features({"portal": image}, mask, False)
    extra = [stats.get(key, np.nan) for key in regions.groups(False)["expanded2"]]
    return [lesion[None], np.concatenate([lesion, extra])[None]], qc["status"]


def predict(args):
    meta = json.loads((args.bundle/"model.json").read_text())
    classes = meta["classes"]
    if (meta["version"] != 1 or tuple(meta["phases"]) != radar.PHASES or
            classes != ["HCC", "ICC", "Metastasis", "HH"]):
        raise ValueError("Incompatible Expanded2 model")
    paths = {phase: (args.case/(phase+".nii.gz")).resolve() for phase in radar.PHASES}
    for path in paths.values():
        if len(nib.load(path).shape) != 3:
            raise ValueError(f"Expected a 3D CT: {path}")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    radar_root = args.work/"damo-radar/ckpt"
    os.environ.update(MODEL_ROOT=str(radar_root), CONFIGS_ROOT=str(radar_root))
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp)/"results"
        stage.mkdir()
        scans = Path(tmp)/"input"
        scans.mkdir()
        (scans/"case_0000.nii.gz").symlink_to(paths["portal"])
        masks = []
        for f in FOLDS:
            folder = Path(tmp)/f"fold_{f}"
            subprocess.run([args.nn_env/"bin/nnUNetv2_predict_from_modelfolder",
                            "-i", scans, "-o", folder, "-m", args.bundle/"segmenter",
                            "-f", str(f), "-chk", "checkpoint_final.pth", "-npp", "1", "-nps", "1"],
                           check=True, env=dict(os.environ, nnUNet_compile="false"))
            mask = stage/f"mask_fold_{f}.nii.gz"
            (folder/"case.nii.gz").rename(mask)
            masks.append(mask)
        radar.extract(pd.DataFrame([paths], index=["case"]), args.work)
        features = {}
        for phase, path in paths.items():
            vec = np.load(radar.cache_path(args.work, "case", phase, path), allow_pickle=False)
            if vec.shape != (256,) or not np.isfinite(vec).all():
                raise ValueError(f"Invalid RADAR vector for {phase}")
            features[phase] = vec.astype(float)[None]
        portal = features["portal"]
        diff = np.stack([features[p]-portal for p in rr.fusion.EXTRA], axis=1)
        probabilities, statuses = [], []
        for f, mask in enumerate(masks):
            matrices, status = local_inputs(paths["portal"], mask)
            with np.load(args.bundle/f"head_{f}.npz", allow_pickle=False) as state:
                probabilities.append(predict_head(state, portal, diff, matrices)[0])
            statuses.append(status)
        mean = np.mean(probabilities, axis=0)
        if not np.isfinite(mean).all():
            raise ValueError("Invalid prediction")
        result = dict(prediction=classes[mean.argmax()], probabilities=dict(zip(classes, mean)),
                      mask_status=statuses, fold_probabilities=np.asarray(probabilities).tolist())
        text = json.dumps(result, indent=2, allow_nan=False)
        (stage/"prediction.json").write_text(text)
        stage.rename(args.output)
        print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("export", "predict"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--work", type=Path, required=True)
        cmd.add_argument("--bundle", type=Path, required=True)
        if name == "export":
            cmd.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
            cmd.add_argument("--segmenter", type=Path, default=Path("nnUNet_results")/local.DATASET/MODEL)
        else:
            cmd.add_argument("--case", type=Path, required=True)
            cmd.add_argument("--output", type=Path, required=True)
            cmd.add_argument("--nn-env", type=Path, default=Path("nnunet_env"))
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.bundle = args.bundle.resolve()
    with threadpool_limits(limits=1):
        (export if args.action == "export" else predict)(args)
