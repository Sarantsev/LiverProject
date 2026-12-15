"""Compare Expanded2, AP-PVP statistics, and AP-PVP statistics plus 3D textures."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import ndimage


def size_features(sizes):
    """Short/small emphasis, long/large emphasis, and size-distribution entropy."""
    sizes = np.asarray(sizes, dtype=float)
    counts = np.unique(sizes, return_counts=True)[1]
    p = counts / counts.sum()
    return [np.mean(sizes ** -2), np.mean(sizes ** 2), -np.sum(p * np.log2(p))]


def textures(image, roi):
    # Fixed 25 HU bins. Zero is reserved for the background and padded border.
    bins = np.floor(image[roi] / 25).astype(np.int32)
    grid = np.zeros(roi.shape, dtype=np.int32)
    grid[roi] = bins - bins.min() + 1
    grid = np.pad(grid, 1)
    points = np.array(np.nonzero(grid))
    levels = grid[tuple(points)]
    zones = []
    structure = np.ones((3, 3, 3), dtype=bool)
    for level in np.unique(levels):
        labels, _ = ndimage.label(grid == level, structure=structure)
        zones.extend(np.bincount(labels.ravel())[1:])

    dependence = np.ones(len(levels), dtype=int)
    directions = itertools.product((-1, 0, 1), repeat=3)
    directional_runs = []
    for direction in directions:
        if direction <= (0, 0, 0):
            continue
        step = np.asarray(direction)[:, None]
        before = grid[tuple(points - step)] == levels
        after = grid[tuple(points + step)] == levels
        dependence += before.astype(int) + after.astype(int)
        heads = points[:, ~before]
        values = levels[~before]
        lengths = np.ones(len(values), dtype=int)
        active = np.arange(len(values))
        while active.size:
            heads = heads + step
            keep = grid[tuple(heads)] == values[active]
            active = active[keep]
            heads = heads[:, keep]
            lengths[active] += 1
        directional_runs.append(size_features(lengths))
    # Marginals of GLSZM (26-connectivity), GLRLM (13 directions), GLDM (alpha=0).
    return np.concatenate([size_features(zones), np.mean(directional_runs, axis=0),
                           size_features(dependence)])


def extract(portal, arterial, mask, qc, expected):
    import nibabel as nib
    import SimpleITK as sitk
    import train_radar_regions as regions

    scan = nib.load(portal)
    crop, rois = regions.regions(np.asarray(nib.load(mask).dataobj, dtype=bool), nib.affines.voxel_sizes(scan.affine))
    fixed = sitk.ReadImage(str(portal), sitk.sitkFloat32)
    start = [int(s.start) for s in crop]
    shape = [int(s.stop-s.start) for s in crop]
    patch = sitk.RegionOfInterest(fixed, shape, start)
    tx = sitk.Euler3DTransform()
    tx.SetCenter(qc["arterial_center"])
    tx.SetParameters(qc["arterial_transform"])
    moving = sitk.ReadImage(str(arterial), sitk.sitkFloat32)
    ap = sitk.Resample(moving, patch, tx, sitk.sitkLinear, float("nan"), sitk.sitkFloat32)
    delta = sitk.GetArrayFromImage(ap).T - np.asarray(scan.dataobj[crop], dtype=np.float32)
    if not np.allclose(regions.stats(delta, rois["core"]), expected, atol=1e-4):
        raise ValueError(f"AP-PVP differs from regions_multi for {portal}")
    return textures(delta, rois["core"])


def run(args):
    import pandas as pd
    import SimpleITK as sitk
    import train_radar_spatial as spatial
    from train_radar_regions import local, rr, report, STATS

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    tasks, protocol, ids, classes, folds, y, portal, diff, matrices, settings, ref = spatial.inputs(args)
    multi = args.work/"regions_multi"
    phases = json.loads((multi/"protocol.json").read_text())["images"]
    if len(phases) != 3*len(ids):
        raise ValueError("Expected multi-phase registration cache")
    frame = pd.read_csv(multi/"features.csv", dtype={"patient_id": str}).set_index("patient_id").loc[ids]
    stats = frame[["ap_vp_"+name for name in STATS]].to_numpy()
    cache = args.out/"texture_cache"
    cache.mkdir(exist_ok=True, parents=True)
    protocol["texture_script"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    protocol["registration_inputs"] = phases
    local.protect(args.out/"protocol.json", protocol)
    values = np.full((len(ids), 9), np.nan)
    for i, (image, mask, _) in enumerate(tasks):
        if not np.isfinite(stats[i]).all():
            continue
        source, size, stamp = phases[3*i+2]
        path = Path(source)
        if str(image) != phases[3*i][0] or [path.stat().st_size, path.stat().st_mtime_ns] != [size, stamp]:
            raise ValueError(f"Registration inputs changed for {ids[i]}")
        dest = cache/f"{i}.json"
        if not dest.exists():
            _, qc = json.loads((multi/"cache"/f"{i}.json").read_text())
            data = extract(image, path, mask, qc, stats[i])
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(data.tolist(), allow_nan=False))
            tmp.replace(dest)
        values[i] = json.loads(dest.read_text())
        if (i+1) % 25 == 0:
            print(f"Processed {i+1}/{len(ids)}", flush=True)
    groups = [stats, np.column_stack([stats, values])]
    good = np.isfinite(groups[1]).all(1)
    print(f"Usable AP-PVP: {good.sum()}/{len(ids)}", flush=True)
    names = ["expanded2", "ap_vp_stats", "ap_vp_stats_texture"]
    probs = compare_groups(args.out, ids, classes, folds, y, portal, diff, matrices, settings, ref, groups, names)
    contrast = args.out/"texture_vs_stats"
    contrast.mkdir(exist_ok=True)
    report(contrast, ids, classes, y, names[1:], probs[1:], folds)


def compare_groups(out, ids, classes, folds, y, portal, diff, matrices, settings, ref, groups, names):
    """Fit additions to Expanded2 with train-only scaling and inner penalty selection."""
    import train_radar_spatial as spatial
    from train_radar_regions import local, rr, report

    probs = np.full((3, len(ids), len(classes)), np.nan)
    probs[0] = ref
    for fold in range(5):
        tr, va = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        splits = [(tr[a], tr[b]) for a, b in spatial.StratifiedKFold(5).split(tr, y[tr])]
        scores = [{v: [] for v in (None, *rr.LAMBDAS)} for _ in groups]
        for index, (a, b) in enumerate(splits+[(tr, va)]):
            final = index == len(splits)
            _, base = spatial.base_logits(portal, diff, matrices, settings[fold], y, a)
            if final and not np.allclose(local.softmax(base[b], axis=1), ref[b], atol=1e-5):
                raise ValueError("Expanded2 baseline mismatch")
            for j, matrix in enumerate(groups):
                good = np.isfinite(matrix).all(1)
                valid = a[good[a]]
                if len(valid) < 2:
                    raise ValueError(f"Insufficient training features for {names[j+1]}")
                scaler = local.StandardScaler().fit(matrix[valid])
                z = np.zeros_like(matrix)
                z[good] = scaler.transform(matrix[good]).clip(-5, 5)
                grid = scores[j]
                candidates = [max(grid, key=lambda v: np.mean(grid[v]))] if final else grid
                for penalty in candidates:
                    logits = base[b]
                    if penalty is not None:
                        w = rr.residual(z[valid], base[valid], y[valid], (penalty,))
                        logits = logits + z[b] @ w
                    if final:
                        probs[j+1,b] = local.softmax(logits, axis=1)
                        probs[j+1,b[~good[b]]] = ref[b[~good[b]]]
                    else:
                        grid[penalty].append(local.f1_score(y[b], logits.argmax(1), average="macro"))
        print(f"Fold {fold+1}/5 complete", flush=True)
    report(out, ids, classes, y, names, probs, folds)
    return probs


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.out = args.work/"ap_vp_texture"
    with threadpool_limits(limits=1):
        run(args)
