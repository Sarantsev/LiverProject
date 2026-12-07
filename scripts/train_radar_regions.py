"""Paired exploratory ablations on the existing local_screen masks and splits.
Adapted from doi:10.3389/fonc.2026.1907000. No manual lesion or liver ROIs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage
from threadpoolctl import threadpool_limits

import train_radar_local as local
from train_radar_local import rr

BASE = "pca_l2_local"
PORTAL = ("expanded2", "ring2", "ring3", "ring5")
STATS = ("mean", "std", "p10", "median", "p90", "entropy", "contrast", "homogeneity")


def regions(mask, spacing):
    """Distances between voxel centres in mm. Exclude all satellite lesions from shells."""
    mask = np.asarray(mask, dtype=bool)
    labels, n = ndimage.label(mask, structure=np.ones((3,)*3, bool))
    if not n:
        return None
    main = labels == (np.bincount(labels.ravel())[1:].argmax()+1)
    box = ndimage.find_objects(main.astype(np.uint8), max_label=1)[0]
    pad = np.ceil(5 / np.asarray(spacing)).astype(int)
    crop = tuple(slice(max(0, s.start-p), min(size, s.stop+p))
                 for s, p, size in zip(box, pad, mask.shape))
    core = main[crop]
    distance = ndimage.distance_transform_edt(~core, sampling=spacing)
    rings = {f"ring{r}": (~mask[crop]) & (distance <= r+1e-6) for r in (2, 3, 5)}
    return crop, dict(core=core, expanded2=core | rings["ring2"], **rings)


def stats(image, roi):
    v = image[roi].astype(float)
    if not len(v) or not np.isfinite(v).all():
        return [np.nan]*len(STATS)
    # 25 HU bin width. Symmetric in-plane GLCM contrast and homogeneity.
    q = np.floor(v/25).astype(np.int32)
    _, freq = np.unique(q, return_counts=True)
    grid = np.zeros(roi.shape, dtype=np.float32)
    grid[roi] = q
    pairs = []
    for axis in (0, 1):
        g, m = np.moveaxis(grid, axis, 0), np.moveaxis(roi, axis, 0)
        pairs.append((g[1:] - g[:-1])[m[1:] & m[:-1]]**2)
    d = np.concatenate(pairs)
    return [v.mean(), v.std(), *np.percentile(v, [10, 50, 90]), local.entropy(freq/len(v)),
            d.mean() if len(d) else 0., (1/(1+d)).mean() if len(d) else 0.]


def align(fixed, source, crop, roi, qc, phase):
    """Estimate a rigid moving-to-portal alignment, resample only the lesion neighbourhood."""
    import SimpleITK as sitk
    moving = sitk.ReadImage(str(source), sitk.sitkFloat32)
    start = np.array([s.start for s in crop])
    end = np.array([s.stop for s in crop])
    centre = fixed.TransformContinuousIndexToPhysicalPoint(((start+end-1)/2).tolist())
    pad = np.ceil(55/np.array(fixed.GetSpacing())).astype(int)
    lo = np.maximum(0, start-pad)
    hi = np.minimum(fixed.GetSize(), end+pad)
    patch = sitk.RegionOfInterest(fixed, (hi-lo).tolist(), lo.tolist())
    transform = sitk.Euler3DTransform()
    transform.SetCenter(centre)
    reg = sitk.ImageRegistrationMethod()
    reg.SetInitialTransform(transform, inPlace=True)
    reg.SetMetricAsMattesMutualInformation(40)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.12, 2023)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel([2, 1])
    reg.SetSmoothingSigmasPerLevel([2., 0.])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.5, minStep=0.02, numberOfIterations=80)
    reg.SetOptimizerScalesFromPhysicalShift()
    clamp = lambda im: sitk.Clamp(im, lowerBound=-200, upperBound=350)
    reg.Execute(clamp(patch), clamp(moving))
    shift = float(np.linalg.norm(transform.GetTranslation()))
    angle = float(np.rad2deg(np.linalg.norm(transform.GetParameters()[:3])))
    metric = float(reg.GetMetricValue())
    qc.update({phase+"_shift_mm": shift, phase+"_angle_deg": angle,
               phase+"_metric": metric, phase+"_transform": list(transform.GetParameters()),
               phase+"_center": list(centre)})
    if not np.isfinite([metric, shift, angle]).all() or shift > 30 or angle > 15:
        raise ValueError(f"{phase} registration outside motion limits")
    grid = sitk.RegionOfInterest(fixed, (end-start).tolist(), start.tolist())
    res = sitk.Resample(moving, grid, transform, sitk.sitkLinear, float("nan"), sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(res).transpose(2, 1, 0)
    if not np.isfinite(arr[roi]).all():
        raise ValueError(f"{phase} incomplete ROI coverage")
    return arr


def features(paths, pred, multi):
    ct, lab = nib.load(paths["portal"]), nib.load(pred)
    if ct.shape != lab.shape or len(ct.shape) != 3 or not np.allclose(
            ct.affine, lab.affine, atol=1e-3, rtol=0):
        raise ValueError(f"Portal geometry differs from {pred}")
    spacing = nib.affines.voxel_sizes(ct.affine)
    axes = ct.affine[:3, :3]/spacing
    if ct.header.get_xyzt_units()[0] not in ("unknown", "mm") or not np.allclose(
            axes.T @ axes, np.eye(3), atol=1e-4):
        raise ValueError("Expected orthogonal CT grid in millimetres")
    mask = np.asarray(lab.dataobj)
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError(f"Non-binary mask {pred}")
    result = regions(mask.astype(bool), spacing)
    if result is None:
        return {}, {"status": "empty"}
    crop, rois = result
    qc = {name+"_voxels": int(roi.sum()) for name, roi in rois.items()}
    qc["status"] = "ok"
    v = np.asarray(ct.dataobj[crop], dtype=np.float32)
    row = {}

    def add(key, img, region):
        row.update({key+"_"+k: float(val) for k, val in zip(STATS, stats(img, rois[region]))})

    for region in PORTAL:
        add(region, v, region)
    if multi:
        import SimpleITK as sitk
        fixed = sitk.ReadImage(str(paths["portal"]), sitk.sitkFloat32)
        try:
            c, a = [align(fixed, paths[p], crop, rois["expanded2"], qc, p)
                    for p in ("non_contrast", "arterial")]
        except (RuntimeError, ValueError) as exc:
            qc.update(status="registration_failed", reason=str(exc))
            return row, qc
        for name, img in (("nc", c), ("ap", a)):
            add(name, img, "core")
            add(name+"_expanded2", img, "expanded2")
        for name, img in (("ap_nc", a-c), ("vp_nc", v-c), ("ap_vp", a-v)):
            add(name, img, "core")
    return row, qc


def groups(multi):
    keys = {r: [r] for r in PORTAL}
    if multi:
        native = ["nc", "ap"]  # portal core already present in local_screen
        subtraction = ["ap_nc", "vp_nc", "ap_vp"]
        expanded = ["nc_expanded2", "ap_expanded2", "expanded2"]
        keys.update(native=native, subtraction=subtraction, native_expanded2=expanded,
                    fusion=native+subtraction+expanded)
    return {name: [key+"_"+s for key in prefixes for s in STATS] for name, prefixes in keys.items()}


def fit_groups(portal, diff, y, tr, va, matrices, params, reference):
    """Reuse the phase rank and penalty selected on this outer train by local_screen."""
    rank, penalty = int(params["rank"]), float(params["phase_l2"])
    parts = []
    for a, b in local.StratifiedKFold(5).split(tr, y[tr]):
        parts.append((tr[a], tr[b]))
    parts.append((tr, va))
    blocks = []
    for a, b in parts:
        model, _ = rr.probe(portal[a], y[a])
        base = model.decision_function(portal)
        pc, _, _ = local.designs(diff, matrices[BASE], a, rank)
        w = rr.residual(pc[a], base[a], y[a], (penalty,))
        blocks.append((a, b, base + pc @ w))

    results, chosen, baseline_probs = {}, {}, {}
    for name, matrix in matrices.items():
        candidates = [float(params["local_l2"])] if name == BASE else rr.LAMBDAS
        scores = {l: [] for l in candidates}
        good = np.isfinite(matrix).all(1)
        for index, (a, b, logits) in enumerate(blocks):
            valid = a[good[a]]
            if not len(valid):
                raise ValueError(f"No valid training regions for {name}. Check qc.csv")
            scaler = local.StandardScaler().fit(matrix[valid])
            z = np.zeros_like(matrix)
            z[good] = scaler.transform(matrix[good]).clip(-5, 5)
            final = index == len(blocks)-1
            if final:
                chosen[name] = max(scores, key=lambda key: np.mean(scores[key]))
            for l in ([chosen[name]] if final else candidates):
                w = rr.residual(z[valid], logits[valid], y[valid], (l,))
                prob = local.softmax(logits[b] + z[b] @ w, axis=1)
                if name == BASE:
                    baseline_probs[index] = prob
                else:
                    prob[~good[b]] = baseline_probs[index][~good[b]]
                if final:
                    results[name] = prob
                else:
                    scores[l].append(local.f1_score(y[b], prob.argmax(1), average="macro",
                                                    labels=range(4), zero_division=0))
        if name == BASE and not np.allclose(results[BASE], reference[va], atol=1e-6, rtol=1e-5):
            raise ValueError("Cannot reproduce local_screen probabilities. Check config and environment.")
    return np.stack(list(results.values())), chosen


def report(out, ids, classes, y, names, probs, folds):
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(-1), 1):
        raise ValueError("Invalid OOF probabilities")
    preds = probs.argmax(2)
    boot = rr.bootstrap_f1(y, preds, 5000, 0)
    icc, meta, hh = [classes.index(c) for c in ("ICC", "Metastasis", "HH")]
    summary, per_class = [], []
    labels = np.asarray(classes)
    for i, (name, p, pred) in enumerate(zip(names, probs, preds)):
        m = rr.metrics.cls_metrics(y, pred, p, 4)
        cm = np.asarray(m["confusion"])
        lo, hi = np.quantile(boot[:, i]-boot[:, 0], [.025, .975])
        summary.append(dict(model=name, **{k: m[k] for k in rr.metrics.SUMMARY_KEYS},
                            delta_f1=m["macro_f1"]-summary[0]["macro_f1"] if i else 0.,
                            low=lo, high=hi, ICC_to_Meta=cm[icc, meta], Meta_to_ICC=cm[meta, icc],
                            malignant_to_HH=cm[:, hh].sum()-cm[hh, hh],
                            corrected=int(((preds[0] != y) & (pred == y)).sum()),
                            lost=int(((preds[0] == y) & (pred != y)).sum())))
        for j, label in enumerate(classes):
            per_class.append(dict(model=name, diagnosis=label,
                                  **{k: m["per_"+k][j] for k in ("sens", "spec", "f1", "auc")}))
        folder = out / name
        folder.mkdir(exist_ok=True)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(folder/"confusion_total.csv")
        pd.DataFrame(dict(patient_id=ids, fold=folds, true=labels[y], pred=labels[pred],
                          **dict(zip(["p_"+c for c in classes], p.T)))).to_csv(folder/"per_patient.csv", index=False)
    pd.DataFrame(per_class).to_csv(out/"per_class.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(out/"summary.csv", index=False)
    print(table.round(4).to_string(index=False))
    print("Exploratory paired patient intervals, unadjusted for multiple comparisons.", out)


def run(args):
    work = args.work.resolve()
    src = args.baseline or work/"local_screen"
    multi = args.mode == "multi"
    if multi:
        import SimpleITK as sitk
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    out = args.out or work/("regions_" + args.mode)
    spec = json.loads((src/"protocol.json").read_text())
    ids, _, classes, y5, merge, x, portal, diff = rr.load_data(work, args.config)
    y = merge[y5].argmax(1)
    if (spec["mode"] != "screen" or spec["patients"] != ids.tolist() or spec["labels"] != y5.tolist()
            or spec["classes"] != classes or spec["features"] != hashlib.sha256(x.tobytes()).hexdigest()):
        raise ValueError("RADAR inputs differ from local_screen")

    def read(name):
        df = pd.read_csv(src/name, dtype={"patient_id": str}).set_index("patient_id")
        if not df.index.is_unique or set(df.index) != set(ids):
            raise ValueError(f"Patient mismatch in {name}")
        return df.loc[ids]

    reference = read(BASE+"/oof.csv")
    if not np.array_equal(reference.true, np.asarray(classes)[y]) or set(reference.fold) != set(range(5)):
        raise ValueError("Unexpected labels or folds in baseline")
    local_x = read("local.csv")[list(local.FIELDS)].to_numpy(float)
    original = reference[["p_"+c for c in classes]].to_numpy()
    params = pd.read_csv(src/"fold_f1.csv").set_index("fold")
    folds = reference.fold.to_numpy()
    cfg = yaml.safe_load(args.config.read_text())
    man = pd.read_csv(cfg["data"]["manifest"], dtype={"patient_id": str})
    images = rr.radar.inputs(man, cfg["classifier"]["class_names"]).loc[ids]
    signatures = []
    for i, (path, size, stamp) in enumerate(spec["masks"]):
        p = Path(path)
        if [p.stat().st_size, p.stat().st_mtime_ns] != [size, stamp]:
            raise ValueError(f"Mask changed: {p}")
        if p.name[:-7] not in spec["splits"][int(folds[i])]["val"]:
            raise ValueError(f"Mask not from held-out fold: {p}")
        for phase in (("portal", "non_contrast", "arterial") if multi else ("portal",)):
            img = Path(images.iloc[i][phase]).resolve()
            signatures.append([str(img), img.stat().st_size, img.stat().st_mtime_ns])
    if len(spec["masks"]) != len(ids):
        raise ValueError("Incomplete mask list")
    out.mkdir(parents=True, exist_ok=True)
    if not (out/"protocol.json").exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh --out")
    sources = [Path(__file__), Path(local.__file__), Path(rr.__file__), src/"local.csv",
               src/"fold_f1.csv", src/BASE/"oof.csv", src/"protocol.json"]
    local.protect(out/"protocol.json", dict(mode=args.mode, images=signatures,
                  digest=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()))
    cache = out/"cache"
    cache.mkdir(exist_ok=True)
    records, quality = [], []
    print(f"Exploratory screen: {len(ids)} patients, {args.mode}, baseline {src}", flush=True)
    for i, pid in enumerate(ids):
        dest = cache/f"{i}.json"
        if not dest.exists():
            row, qc = features(images.iloc[i].to_dict(), spec["masks"][i][0], multi)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps([row, qc]))
            tmp.replace(dest)
        row, qc = json.loads(dest.read_text())
        records.append(row)
        quality.append(dict(patient_id=pid, **qc))
        if (i+1) % 20 == 0:
            print(f"features {i+1}/{len(ids)}", flush=True)
    qc = pd.DataFrame(quality)
    qc.to_csv(out/"qc.csv", index=False)
    print(qc.status.value_counts().to_dict(), flush=True)
    table = pd.DataFrame(records, index=ids)
    table.to_csv(out/"features.csv", index_label="patient_id")
    matrices = {BASE: local_x}
    for name, cols in groups(multi).items():
        matrices[name] = np.column_stack([local_x, table.reindex(columns=cols).to_numpy(float)])
    oof = np.full((len(matrices), len(ids), 4), np.nan)
    for f in range(5):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        dest = out/f"fold{f}.npz"
        if not dest.exists():
            p, chosen = fit_groups(portal, diff, y, tr, va, matrices, params.loc[f], original)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, p=p, val=va, weights=json.dumps(chosen))
            tmp.replace(dest)
        with np.load(dest, allow_pickle=False) as data:
            if not np.array_equal(va, data["val"]):
                raise ValueError(f"Validation indices changed for fold {f}")
            oof[:, va] = data["p"]
        print(f"[{f+1}/5] Macro-F1", {name: round(local.f1_score(y[va], p[va].argmax(1),
              average="macro", labels=range(4), zero_division=0), 4)
              for name, p in zip(matrices, oof)}, flush=True)
    report(out, ids, classes, y, matrices, oof, folds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["portal", "multi"])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    rr.torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
