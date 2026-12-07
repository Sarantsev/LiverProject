"""Portal lesion radiomics added to four-phase RADAR. Run with PYTHONPATH=.
screen: exploratory, fixed OOF segmentations and their original folds.
repeated: train one nnU-Net per outer split, predict both partitions with it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import train_radar_repeated as rr

DATASET = "Dataset501_MCTLiver"
TRAINER = "nnUNetTrainer_250epochs"
METHODS = ("pca_l2", "pca_l2_local")
FIELDS = ("log_volume_ml", "log_components", "largest_fraction", "sphericity_voxel",
          "axis_ratio", "flatness", "hu_mean", "hu_std", "hu_p10", "hu_median",
          "hu_p90", "hu_iqr", "hu_mad", "entropy", "glcm_contrast", "glcm_homogeneity",
          "glcm_energy", "glcm_entropy")


def entropy(prob):
    p = prob[prob > 0]
    return float(-p @ np.log2(p))


def radiomics(image, prediction):
    """Physical burden over all components. Shape and HU on largest 26-connected focus."""
    ct, mask = nib.load(image), nib.load(prediction)
    if (len(ct.shape) != 3 or ct.shape != mask.shape or
            not np.allclose(ct.affine, mask.affine, atol=1e-3, rtol=0)):
        raise ValueError(f"Portal/mask geometry mismatch: {prediction}")
    raw = np.asarray(mask.dataobj)
    if not np.all((raw == 0) | (raw == 1)):
        raise ValueError(f"Expected binary nnU-Net prediction: {prediction}")
    if not raw.any():
        return np.full(len(FIELDS), np.nan)
    # Crop before connected components to limit RAM.
    box = ndimage.find_objects(raw.astype(np.uint8), max_label=1)[0]
    labels, n = ndimage.label(raw[box], structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())[1:]
    roi = labels == sizes.argmax() + 1
    mat = ct.affine[:3, :3]
    unit = ct.header.get_xyzt_units()[0]
    if unit not in ("unknown", "mm") or abs(np.linalg.det(mat)) < 1e-8:
        raise ValueError(f"Expected a nonsingular grid in mm: {image}")
    voxel = abs(np.linalg.det(mat))
    vol = voxel * sizes.max()
    area = 0.
    for axis in range(3):
        face = np.linalg.norm(np.cross(mat[:, (axis+1) % 3], mat[:, (axis+2) % 3]))
        area += face * np.count_nonzero(np.diff(roi, axis=axis, prepend=False, append=False))
    coords = np.argwhere(roi) @ mat.T
    coords -= coords.mean(axis=0)
    inertia = (coords.T @ coords) / len(coords) + mat @ mat.T / 12
    axes = np.sqrt(np.maximum(np.linalg.eigvalsh(inertia), 0))
    hu = np.asarray(ct.dataobj[box], dtype=np.float64)[roi]
    if not np.isfinite(hu).all():
        raise ValueError(f"Invalid HU in lesion: {image}")
    p10, q1, median, q3, p90 = np.percentile(hu, [10, 25, 50, 75, 90])
    # Fixed 10 HU bins over [-200,300), clipped tails. Pool symmetric pairs
    # along the two in-plane axes only (portal slices are anisotropic).
    bins = np.clip(np.floor((hu + 200) / 10), 0, 49).astype(np.int32)
    grid = np.full(roi.shape, -1, dtype=np.int32)
    grid[roi] = bins
    counts = np.zeros((50, 50))
    for axis in (0, 1):
        g = np.moveaxis(grid, axis, 0)
        a, b = g[:-1], g[1:]
        valid = (a >= 0) & (b >= 0)
        counts += np.bincount(a[valid]*50 + b[valid], minlength=2500).reshape(50, 50)
    glcm = (counts + counts.T) / max(1, 2 * counts.sum())
    d = np.subtract.outer(np.arange(50), np.arange(50)) ** 2
    return np.array([np.log1p(voxel * sizes.sum() / 1000), np.log1p(n), sizes.max()/sizes.sum(),
                     (36*np.pi*vol**2)**(1/3)/area, axes[1]/axes[2], axes[0]/axes[2],
                     hu.mean(), hu.std(), p10, median, p90, q3-q1, np.mean(abs(hu-hu.mean())),
                     entropy(np.bincount(bins)/len(bins)), (glcm*d).sum(),
                     (glcm/(1+d)).sum(), (glcm**2).sum(), entropy(glcm)])


def extract(images, masks, ids, root):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (image, mask) in enumerate(zip(images, masks)):
        key = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in (image, mask)]
        dest = root / (hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".npy")
        if not dest.exists():
            values = radiomics(image, mask)
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp, values)
            tmp.replace(dest)
        rows.append(np.load(dest, allow_pickle=False))
        if (i+1) % 25 == 0:
            print(f"portal features {i+1}/{len(ids)}", flush=True)
    frame = pd.DataFrame(rows, index=ids, columns=FIELDS)
    frame.to_csv(root.parent / "local.csv", index_label="patient_id")
    print("Empty masks (RADAR fallback):", frame.isna().all(axis=1).sum(), flush=True)
    return frame.to_numpy()


def designs(diff, local, tr, rank):
    x = diff.reshape(len(diff), -1)
    z = StandardScaler().fit(x[tr]).transform(x)
    pc = PCA(n_components=rank, svd_solver="full").fit(z[tr]).transform(z)
    good = np.isfinite(local).all(axis=1)
    valid = tr[good[tr]]
    if not len(valid):
        raise ValueError("No nonempty training masks")
    scaled = np.zeros_like(local)
    scaled[good] = StandardScaler().fit(local[valid]).transform(local[good]).clip(-5, 5)
    return pc, scaled, good


def predict_pair(base, pc, local, good, y, tr, va, k, penalty, weight):
    # Fix the RADAR model, then learn an additive logit correction on local features.
    w = rr.residual(pc[tr, :k], base[tr], y[tr], (penalty,))
    logits = base + pc[:, :k] @ w
    valid = tr[good[tr]]
    local_w = rr.residual(local[valid], logits[valid], y[valid], (weight,))
    return softmax(logits[va], axis=1), softmax(logits[va] + local[va] @ local_w, axis=1)


def fit(portal, diff, local, y, tr, va):
    splits = [(tr[a], tr[b]) for a, b in StratifiedKFold(5).split(tr, y[tr])]
    ranks = sorted({min(min(len(a)-1 for a, _ in splits), k) for k in (32, 64, 128)})
    scores = {(k, l): [] for k in ranks for l in rr.LAMBDAS}
    inner = []
    for a, b in splits:
        model, _ = rr.probe(portal[a], y[a])
        base = model.decision_function(portal)
        pc, loc, good = designs(diff, local, a, max(ranks))
        inner.append((a, b, base, pc, loc, good))
        for (k, l), values in scores.items():
            w = rr.residual(pc[a, :k], base[a], y[a], (l,))
            pred = (base[b] + pc[b, :k] @ w).argmax(1)
            values.append(f1_score(y[b], pred, labels=range(4), average="macro", zero_division=0))
    k, l = max(scores, key=lambda key: np.mean(scores[key]))
    local_scores = {}
    for weight in rr.LAMBDAS:
        vals = []
        for a, b, base, pc, loc, good in inner:
            _, prob = predict_pair(base, pc, loc, good, y, a, b, k, l, weight)
            vals.append(f1_score(y[b], prob.argmax(1), labels=range(4), average="macro", zero_division=0))
        local_scores[weight] = np.mean(vals)
    weight = max(local_scores, key=local_scores.get)
    model, c = rr.probe(portal[tr], y[tr])
    pc, loc, good = designs(diff, local, tr, k)
    pair = predict_pair(model.decision_function(portal), pc, loc, good, y, tr, va, k, l, weight)
    return np.stack(pair), dict(C=c, rank=k, phase_l2=l, local_l2=weight)


def screen_folds(ids, cases, pre, csv):
    seg = json.loads((pre / "splits_final.json").read_text())
    tab = pd.read_csv(csv, dtype={"patient_id": str}).set_index("patient_id")
    if not tab.index.is_unique or set(tab.index) != set(ids) or len(seg) != 5:
        raise ValueError("Expected five segmentation folds covering the RADAR cohort")
    tab = tab.loc[ids]
    masks = [Path(p) for p in tab.pred_mask_path]
    folds = []
    for i, s in enumerate(seg):
        va = np.flatnonzero(tab.fold.to_numpy() == i)
        tr = np.flatnonzero(tab.fold.to_numpy() != i)
        if (not len(va) or set(cases[va]) != set(s["val"]) or set(cases[tr]) != set(s["train"])):
            raise ValueError(f"OOF CSV disagrees with nnU-Net split {i}")
        for j in va:
            if masks[j].name != cases[j]+".nii.gz" or masks[j].parent.name != f"fold{i}":
                raise ValueError(f"Unexpected prediction path: {masks[j]}")
        folds.append((tr, va))
    if not tab.fold.isin(range(5)).all():
        raise ValueError("Unknown fold")
    return folds, masks


def protect(path, obj):
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"Changed inputs or protocol at {path}. Use a fresh --out.")
    else:
        path.write_text(json.dumps(obj, indent=2))


def segment(args, raw, pre, root, splits, i):
    # Separate results and splits per repeat. Reuse Dataset501's existing plan and CT cache.
    # nnU-Net trains only on outer train. Always predict with checkpoint_final.
    r, f = divmod(i, 5)
    run = root / f"repeat{r}"
    dest = run / "preprocessed" / DATASET
    dest.mkdir(parents=True, exist_ok=True)
    for src in pre.iterdir():
        if src.name == "splits_final.json":
            continue
        target = dest / src.name
        if not target.is_symlink():
            target.symlink_to(src.resolve(), target_is_directory=src.is_dir())
        elif target.resolve() != src.resolve():
            raise ValueError(f"Unexpected preprocessing link {target}")
    protect(dest / "splits_final.json", splits[r*5:r*5+5])
    results = run / "results"
    model = results / DATASET / f"{TRAINER}__nnUNetPlans__3d_fullres" / f"fold_{f}"
    env = dict(os.environ, nnUNet_raw=str(raw.parent), nnUNet_results=str(results),
               nnUNet_preprocessed=str(dest.parent), nnUNet_compile="false")
    nn = args.nnenv.resolve() / "bin"
    if not (model / "checkpoint_final.pth").is_file():
        cmd = [nn / "nnUNetv2_train", "501", "3d_fullres", str(f), "-tr", TRAINER]
        if (model / "checkpoint_latest.pth").exists():
            cmd.append("--c")
        subprocess.run(cmd, env=env, check=True)
    if not (model / "checkpoint_final.pth").is_file():
        raise RuntimeError(f"Missing final checkpoint: {model}")
    pred = run / f"pred{f}"
    if not (pred / "complete").exists():
        subprocess.run([nn / "nnUNetv2_predict", "-i", raw / "imagesTr", "-o", pred,
                        "-d", "501", "-c", "3d_fullres", "-tr", TRAINER, "-f", str(f),
                        "-chk", "checkpoint_final.pth", "--continue_prediction"], env=env, check=True)
        for case in splits[i]["train"] + splits[i]["val"]:
            if not (pred / (case+".nii.gz")).is_file():
                raise FileNotFoundError(f"No prediction for {case}")
        (pred / "complete").touch()
    return pred


def report(out, ids, classes, y, oof, fold_ids):
    if not np.isfinite(oof).all() or (oof < 0).any() or not np.allclose(oof.sum(-1), 1):
        raise ValueError("Invalid OOF predictions")
    avg = oof.mean(axis=0)
    boot = rr.bootstrap_f1(y, avg.argmax(-1), 5000, 0)
    labels = np.asarray(classes)
    summary, per_class, repeats = [], [], []
    for i, name in enumerate(METHODS):
        folder = out / name
        folder.mkdir(exist_ok=True)

        def table(p):
            return pd.DataFrame(dict(patient_id=ids, true=labels[y], pred=labels[p.argmax(1)],
                                     **dict(zip(["p_"+c for c in classes], p.T))))

        frames = []
        for r, p in enumerate(oof[:, i]):
            frames.append(table(p).assign(repeat=r, fold=fold_ids[r]))
            m = rr.metrics.cls_metrics(y, p.argmax(1), p, 4)
            repeats.append(dict(model=name, repeat=r, **{k: m[k] for k in rr.metrics.SUMMARY_KEYS}))
        pd.concat(frames).to_csv(folder / "oof.csv", index=False)
        p = avg[i]
        table(p).to_csv(folder / "per_patient.csv", index=False)
        m = rr.metrics.cls_metrics(y, p.argmax(1), p, 4)
        pd.DataFrame(m["confusion"], index=classes, columns=classes).to_csv(folder / "confusion_total.csv")
        summary.append(dict(model=name, patients=len(ids), **{k: m[k] for k in rr.metrics.SUMMARY_KEYS}))
        for c, label in enumerate(classes):
            per_class.append(dict(model=name, diagnosis=label, n=int((y == c).sum()),
                                  **{k: m["per_"+k][c] for k in ("sens", "spec", "f1", "auc")}))
    lo, hi = np.quantile(boot[:, 1]-boot[:, 0], [0.025, 0.975])
    delta = summary[1]["macro_f1"] - summary[0]["macro_f1"]
    correct = avg.argmax(-1) == y
    paired = [dict(delta_macro_f1=delta, low=lo, high=hi,
                   corrected=int((correct[1] & ~correct[0]).sum()), lost=int((correct[0] & ~correct[1]).sum()))]
    for key, rows in (("summary", summary), ("per_class", per_class), ("per_repeat", repeats), ("paired_f1", paired)):
        pd.DataFrame(rows).to_csv(out / (key+".csv"), index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    print(pd.DataFrame(paired).round(4).to_string(index=False))
    print("Done:", out)


def run(args):
    work = args.work.resolve()
    out = (args.out or work / ("local_" + args.mode)).resolve()
    raw = Path(os.getenv("nnUNet_raw", "nnUNet_raw")).resolve() / DATASET
    pre = Path(os.getenv("nnUNet_preprocessed", "nnUNet_preprocessed")).resolve() / DATASET
    ids, names, classes, y5, merge, x, portal, diff = rr.load_data(work, args.config)
    y = merge[y5].argmax(1)
    cfg = yaml.safe_load(args.config.read_text())
    man = pd.read_csv(cfg["data"]["manifest"], dtype={"patient_id": str})
    images = [Path(p) for p in rr.radar.inputs(man, names).loc[ids, "portal"]]
    mapping = pd.read_csv(raw / "pid_map.csv", dtype=str).set_index("patient_id")
    if not mapping.index.is_unique:
        raise ValueError("Repeated patient in pid_map.csv")
    cases = mapping.loc[ids, "case_id"].to_numpy(str)
    if set(mapping.index) != set(ids) or len(set(cases)) != len(ids):
        raise ValueError("Dataset501 and RADAR cohort mismatch")
    if (raw / "experiment.json").exists() and json.loads((raw / "experiment.json").read_text())["phases"] != ["portal"]:
        raise ValueError("Expected a portal-only Dataset501")
    screen = args.mode == "screen"
    if screen:
        print("EXPLORATORY: fixed OOF masks. Training masks may depend on outer validation patients.")
        folds, masks = screen_folds(ids, cases, pre, args.masks)
        for p, pid in zip(masks, ids):
            if not p.is_file() or p.resolve() == Path(mapping.loc[pid, "gt_mask_path"]).resolve():
                raise ValueError(f"Missing or manual mask: {p}")
    else:
        folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(ids, y5))
        for file in (pre / "nnUNetPlans.json", args.nnenv / "bin/nnUNetv2_train",
                     args.nnenv / "bin/nnUNetv2_predict"):
            if not file.is_file():
                raise FileNotFoundError(file)
        for case, p in zip(cases, images):
            if (raw / "imagesTr" / (case+"_0000.nii.gz")).resolve() != p.resolve():
                raise ValueError(f"Expected portal symlink for {case}")
        print("5x5: separate outer nnU-Net fits, shared Dataset501 preprocessing, in-sample train masks")
    splits = [dict(train=cases[a].tolist(), val=cases[b].tolist()) for a, b in folds]
    print(f"{len(ids)} patients, {len(folds)} fits, output {out}", flush=True)
    if args.check_only:
        return
    out.mkdir(exist_ok=True, parents=True)
    sources = [__file__, rr.__file__, rr.radar.__file__]
    protocol = dict(mode=args.mode, patients=ids.tolist(), labels=y5.tolist(), classes=classes,
                    splits=splits, source=str(pre), features=hashlib.sha256(x.tobytes()).hexdigest(),
                    code=hashlib.sha256(b"".join(Path(p).read_bytes() for p in sources)).hexdigest())
    if screen:
        protocol["masks"] = [[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in masks]
    if not (out / "protocol.json").exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh --out directory")
    protect(out / "protocol.json", protocol)
    if screen:
        local = extract(images, masks, ids, out / "features")
    oof = np.full((len(folds)//5, 2, len(ids), 4), np.nan)
    fold_ids = np.full((len(oof), len(ids)), -1)
    scores = []
    for i, (tr, va) in enumerate(folds):
        r, f = divmod(i, 5)
        folder = out / f"fold_{i:02d}"
        folder.mkdir(exist_ok=True)
        dest = folder / "result.npz"
        print(f"[{i+1}/{len(folds)}] repeat={r} fold={f}", flush=True)
        if not dest.exists():
            if not screen:
                pred = segment(args, raw, pre, out, splits, i)
                local = extract(images, [pred / (c+".nii.gz") for c in cases], ids, folder / "features")
            probs, params = fit(portal, diff, local, y, tr, va)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, probs=probs, val=va, params=json.dumps(params))
            tmp.replace(dest)
        with np.load(dest, allow_pickle=False) as data:
            if not np.array_equal(va, data["val"]):
                raise ValueError(f"Invalid fold checkpoint {dest}")
            probs = data["probs"]
            params = json.loads(data["params"].item())
        oof[r][:, va] = probs
        fold_ids[r, va] = f
        row = dict(repeat=r, fold=f, **params)
        for name, p in zip(METHODS, probs):
            row[name] = f1_score(y[va], p.argmax(1), labels=range(4), average="macro")
        scores.append(row)
        pd.DataFrame(scores).to_csv(out / "fold_f1.csv", index=False)
        print(row, flush=True)
    report(out, ids, classes, y, oof, fold_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["screen", "repeated"])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--masks", type=Path, default=Path("work/seg_portal/oof_masks/pred_masks.csv"))
    parser.add_argument("--nnenv", type=Path, default=Path("nnunet_env"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    rr.torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
