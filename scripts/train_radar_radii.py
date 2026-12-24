"""Fixed and combined radii on the original exploratory Expanded2 OOF-mask screen."""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.feature_selection import f_classif
from threadpoolctl import threadpool_limits

from train_radar_spatial import inputs, local, regions, rr

RADII = (-3, -2, -1, 0, 1, 2, 3, 5, 7, 10, 15, 20)
SINGLE = {r: ("expanded2" if r == 2 else f"radius_{r:+d}mm") for r in RADII}
MULTI = {"multi_near": (0, 1, 2, 3), "multi_outer": (0, 2, 5, 10),
         "multi_five": (-2, 0, 2, 5, 10), "multi_all": RADII, "multi_top16": RADII}
GROUPS = {"expanded2": (2,), **{name: (r,) for r, name in SINGLE.items()}, **MULTI}
NAMES = [*GROUPS, "inner_radius", "inner_multi", "inner_any"]


def rois(mask, spacing):
    labels, n = ndimage.label(mask, structure=np.ones((3,)*3, bool))
    if not n:
        return
    main = labels == np.bincount(labels.ravel())[1:].argmax()+1
    del labels
    box = ndimage.find_objects(main.astype(np.uint8), max_label=1)[0]
    pad = np.ceil(max(RADII)/spacing).astype(int)
    crop = tuple(slice(max(0, s.start-p), min(size, s.stop+p))
                 for s, p, size in zip(box, pad, mask.shape))
    core = main[crop].copy()
    del main
    outside = ndimage.distance_transform_edt(~core, sampling=spacing)
    inside = ndimage.distance_transform_edt(np.pad(core, 1), sampling=spacing)[1:-1,1:-1,1:-1]
    for r in RADII:
        if r < 0:
            roi = inside > -r+1e-6
        else:
            roi = core | (~mask[crop] & (outside <= r+1e-6))
        yield r, crop, roi


def extract(image, prediction):
    ct, lab = nib.load(image), nib.load(prediction)
    if len(ct.shape) != 3 or ct.shape != lab.shape or not np.allclose(
            ct.affine, lab.affine, atol=1e-3, rtol=0):
        raise ValueError(f"Portal geometry mismatch: {prediction}")
    spacing = nib.affines.voxel_sizes(ct.affine)
    axes = ct.affine[:3, :3]/spacing
    if ct.header.get_xyzt_units()[0] not in ("unknown", "mm") or not np.allclose(
            axes.T @ axes, np.eye(3), atol=1e-4):
        raise ValueError("Expected millimetres and orthogonal CT axes")
    raw = np.asarray(lab.dataobj)
    if not ((raw == 0) | (raw == 1)).all():
        raise ValueError(f"Non-binary prediction: {prediction}")
    values = np.full((len(RADII), len(regions.STATS)), np.nan)
    sizes = np.zeros(len(RADII), int)
    volume = None
    for i, (_, crop, roi) in enumerate(rois(raw.astype(bool), spacing)):
        if volume is None:
            volume = np.asarray(ct.dataobj[crop], dtype=np.float32)
        sizes[i] = roi.sum()
        if sizes[i]:
            values[i] = regions.stats(volume, roi)
            if not np.isfinite(values[i]).all():
                raise ValueError(f"Nonfinite HU in {image}")
    return values, sizes


def save(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def features(tasks, ids, out):
    cache = out/"cache"
    cache.mkdir(exist_ok=True)
    values, sizes = [], []
    for i, (image, mask, _) in enumerate(tasks):
        path = cache/f"{i}.npz"
        if not path.exists():
            v, n = extract(image, mask)
            save(path, features=v, sizes=n)
        with np.load(path, allow_pickle=False) as z:
            values.append(z["features"])
            sizes.append(z["sizes"])
        if (i+1) % 20 == 0 or i+1 == len(ids):
            print(f"Radiomics {i+1}/{len(ids)}", flush=True)
    names = [f"{r:+d}mm_{s}" for r in RADII for s in regions.STATS]
    table = pd.DataFrame(np.stack(values).reshape(len(ids), -1), index=ids, columns=names)
    table.to_csv(out/"features.csv", index_label="patient_id")
    pd.DataFrame(sizes, index=ids, columns=RADII).to_csv(out/"voxels.csv", index_label="patient_id")
    return table


def correction(matrix, y, train, top=False):
    good = np.isfinite(matrix).all(1)
    valid = train[good[train]]
    if len(valid) < 4 or len(np.unique(y[valid])) < 2:
        return None
    cols = np.arange(matrix.shape[1])
    if top:
        # Keep the 18 base features. Rank only the new columns on this training split.
        extra = matrix[valid, 18:]
        candidates = np.flatnonzero(np.ptp(extra, axis=0) > 0)
        if len(candidates):
            score = f_classif(extra[:, candidates], y[valid])[0]
            candidates = candidates[np.argsort(-np.nan_to_num(score), kind="stable")[:16]]
        cols = np.r_[cols[:18], 18+candidates]
    x = matrix[:, cols]
    scaler = local.StandardScaler().fit(x[valid])
    z = np.zeros_like(x)
    z[good] = scaler.transform(x[good]).clip(-5, 5)
    return valid, good, z, cols


def fold(portal, diff, y, train, val, lesion, matrices, cfg):
    # Match regions.fit_groups: shared phase PCA/penalty, portal probe fitted per split.
    splits = [(train[a], train[b]) for a,b in local.StratifiedKFold(5).split(train, y[train])]
    scores = {name: {l: [] for l in rr.LAMBDAS} for name in GROUPS}
    results, selection = {}, {}
    for index, (a,b) in enumerate(splits+[(train,val)]):
        final = index == len(splits)
        model, _ = rr.probe(portal[a], y[a])
        base = model.decision_function(portal)
        pc, local_x, ok = local.designs(diff, lesion, a, int(cfg["rank"]))
        base += pc @ rr.residual(pc[a], base[a], y[a], (float(cfg["phase_l2"]),))
        valid = a[ok[a]]
        w = rr.residual(local_x[valid], base[valid], y[valid], (float(cfg["local_l2"]),))
        fallback = local.softmax(base[b] + local_x[b] @ w, axis=1)
        for name, matrix in matrices.items():
            data = correction(matrix, y, a, name == "multi_top16")
            grid = scores[name]
            penalties = [max(grid, key=lambda k: np.mean(grid[k]))] if final else grid
            for penalty in penalties:
                p = fallback.copy()
                if data is not None:
                    valid, good, z, cols = data
                    w = rr.residual(z[valid], base[valid], y[valid], (penalty,))
                    usable = good[b]
                    rows = b[usable]
                    p[usable] = local.softmax(base[rows] + z[rows] @ w, axis=1)
                if final:
                    results[name] = p
                    selection[name] = dict(penalty=penalty, inner_f1=float(np.mean(grid[penalty])),
                                           fallback=int(len(b) if data is None else (~good[b]).sum()))
                    if name == "multi_top16":
                        selection[name]["extra_indices"] = [] if data is None else (cols[18:]-18).tolist()
                else:
                    grid[penalty].append(local.f1_score(y[b], p.argmax(1), labels=range(4),
                                                       average="macro", zero_division=0))
    # Prefer the existing baseline on ties. Outer validation labels never select a rule.
    for key, options in (("inner_radius", [n for n in GROUPS if n not in MULTI]),
                         ("inner_multi", MULTI), ("inner_any", GROUPS)):
        best = max(options, key=lambda n: selection[n]["inner_f1"])
        results[key] = results[best]
        selection[key] = dict(selected=best, **selection[best])
    return np.stack([results[n] for n in NAMES]), selection


def plot(out, curve):
    # Dependency-free SVG, with radius plotted on a physical linear scale.
    series = [("macro_f1", "#176da3"), ("ICC_sens", "#aa471c")]
    v = curve[[s for s,_ in series]].to_numpy()*100
    lo, hi = 5*np.floor(v.min()/5)-5, 5*np.ceil(v.max()/5)+5
    def x(r):
        return 65+30*(r+3)
    def y(p):
        return 335-270*(p-lo)/(hi-lo)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="810" height="405" font-family="sans-serif" font-size="13">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="30" y="29" font-size="18">Expanded2 · pooled OOF (%)</text>']
    for tick in np.linspace(lo, hi, 6):
        svg.append(f'<path d="M65 {y(tick)}h690" stroke="#ddd"/><text x="21" y="{y(tick)+4}">{tick:.1f}</text>')
    for r in RADII:
        svg.append(f'<text x="{x(r)}" y="359" text-anchor="middle">{r}</text>')
    svg.append('<text x="345" y="389">Radius (mm)</text>')
    for j, (name, color) in enumerate(series):
        points = " ".join(f"{x(r)},{y(p)}" for r,p in zip(RADII, v[:,j]))
        svg.append(f'<text x="{465+135*j}" y="29" fill="{color}">{name}</text>')
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        for r,p in zip(RADII, v[:,j]):
            svg.append(f'<circle cx="{x(r)}" cy="{y(p)}" r="4" fill="{color}"><title>{r} mm: {p:.2f}%</title></circle>')
    (out/"radius_curve.svg").write_text("\n".join(svg+["</svg>"]))


def run(args):
    tasks, protocol, ids, classes, folds, y, portal, diff, original, settings, ref = inputs(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not (out/"protocol.json").exists() and any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    protocol.update(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    models={k:list(v) for k,v in GROUPS.items()})
    local.protect(out/"protocol.json", protocol)
    print(f"Radius screen: {len(ids)} patients, {len(RADII)} radii, {len(MULTI)} combinations")
    table = features(tasks, ids, out)
    matrices = {}
    for name, radii in GROUPS.items():
        cols = [f"{r:+d}mm_{s}" for r in radii for s in regions.STATS]
        matrices[name] = np.column_stack([original[0], table[cols].to_numpy()])
    np.testing.assert_allclose(matrices["expanded2"], original[1], atol=1e-5, rtol=1e-5)
    probs = np.full((len(NAMES), len(ids), 4), np.nan)
    choices, by_fold = [], []
    for f in range(5):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        dest = out/f"fold{f}.npz"
        if not dest.exists():
            print(f"Fitting fold {f}", flush=True)
            p, selected = fold(portal, diff, y, tr, va, original[0], matrices, settings[f])
            np.testing.assert_allclose(p[0], ref[va], atol=1e-5, rtol=1e-5)
            np.testing.assert_array_equal(p[0].argmax(1), ref[va].argmax(1))
            save(dest, p=p, val=va, selected=json.dumps(selected))
        with np.load(dest, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["val"], va)
            probs[:,va] = data["p"]
            selected = json.loads(data["selected"].item())
        print(f"Fold {f} verified:", {k:v["selected"] for k,v in selected.items() if "selected" in v}, flush=True)
        for j,name in enumerate(NAMES):
            item = dict(selected[name])
            if "extra_indices" in item:
                item["features"] = ",".join(table.columns[item.pop("extra_indices")])
            choices.append(dict(fold=f, model=name, **item))
            by_fold.append(dict(fold=f, model=name, macro_f1=local.f1_score(
                y[va], probs[j,va].argmax(1), average="macro")))
    np.testing.assert_allclose(probs[0], ref, atol=1e-5, rtol=1e-5)
    pd.DataFrame(choices).to_csv(out/"selection.csv", index=False)
    pd.DataFrame(by_fold).to_csv(out/"fold_f1.csv", index=False)
    regions.report(out, ids, classes, y, NAMES, probs, folds)
    summary = pd.read_csv(out/"summary.csv").set_index("model")
    icc = pd.read_csv(out/"per_class.csv").query("diagnosis == 'ICC'").set_index("model")
    curve = summary.loc[list(SINGLE.values())].copy()
    curve.insert(0, "radius_mm", RADII)
    curve["ICC_sens"] = icc.sens
    curve.to_csv(out/"radius_curve.csv")
    plot(out, curve)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.out = (args.out or args.work/"radius_screen").resolve()
    with threadpool_limits(limits=1):
        run(args)
