"""Portal RADAR spatial pooling on fixed nnU-Net OOF masks. Run with PYTHONPATH=.
The frozen four-phase global branch and Expanded2 come from the existing screen.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import train_radar_regions as regions
from train_radar_regions import local, rr

WINDOW = (96, 256, 384)
STRIDES = ((8, 32, 32), (4, 16, 16), (2, 8, 8))
MODELS = ("expanded2", "global_pca_l2", "tumor_mean", "tumor_mean_std",
          "tumor_ring", "multiscale", "multiscale_expanded2")


def prepare(image, mask):
    """Return LAS CT in RADAR D,W,H order and native voxel centres mapped to that grid."""
    ct, pred = nib.load(image), nib.load(mask)
    if (len(ct.shape) != 3 or ct.shape != pred.shape or
            not np.allclose(ct.affine, pred.affine, atol=1e-3, rtol=0)):
        raise ValueError(f"Portal/mask mismatch: {mask}")
    orient = nib.orientations.ornt_transform(nib.orientations.io_orientation(ct.affine),
                                             nib.orientations.axcodes2ornt(("L", "A", "S")))
    labels = np.asarray(pred.as_reoriented(orient).dataobj)
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError(f"Non-binary prediction: {mask}")
    if not labels.any():
        return None
    ct = ct.as_reoriented(orient)
    spacing = nib.affines.voxel_sizes(ct.affine)
    if ct.header.get_xyzt_units()[0] not in ("unknown", "mm") or not np.allclose(
            np.abs(ct.affine[:3, :3]), np.diag(spacing), atol=1e-4, rtol=0):
        raise ValueError(f"Expected axis-aligned CT in mm: {image}")
    box, rois = regions.regions(labels, spacing)
    # Match the pinned RADAR DataFolder target sizes and align_corners=False.
    h, w, d = ct.shape
    target = np.array([int(h*spacing[1]), int(w*spacing[0]), int(d*spacing[2]/5.)])
    if (target <= 0).any():
        raise ValueError(f"Invalid scan size: {image}")
    xyz = np.asarray(ct.dataobj, dtype=np.float32)
    volume = torch.from_numpy(np.array(xyz, order="C", copy=True))[None, None]
    volume = F.interpolate(volume, size=target.tolist(), mode="trilinear", align_corners=False)
    volume = volume.permute(0, 1, 4, 3, 2).contiguous().clamp_(-300, 400)
    volume.sub_(volume.min()).div_(volume.max()+1e-8)
    if not torch.isfinite(volume).all():
        raise ValueError(f"Invalid HU: {image}")
    points = []
    for roi in ("core", "ring5"):
        native = np.argwhere(rois[roi]) + [s.start for s in box]
        mapped = (native+.5) * (target/np.array(ct.shape)) - .5
        points.append(np.ascontiguousarray(mapped[:, ::-1], dtype=np.float32))
    return volume, points


def windows(shape, coords, size):
    """Tile the ROI with overlapping context. Assign each native voxel exactly once."""
    starts, owners = [], []
    for axis, (n, width) in enumerate(zip(shape, size)):
        x = np.clip(coords[:, axis], 0, n-1)
        # Keep a quarter window of context where possible, even on large lesions.
        count = max(1, int(np.ceil((x.max()-x.min())/(width/2))))
        edges = np.linspace(x.min(), x.max(), count+1)
        centers = (edges[:-1]+edges[1:])/2
        start = np.clip(np.rint(centers-(width-1)/2).astype(int), 0, max(0, n-width))
        starts.append(np.unique(start))
        owners.append(start[np.searchsorted(edges[1:-1], x)])
    for origin in itertools.product(*starts):
        selected = np.all(np.asarray(owners).T == origin, axis=1)
        if selected.any():
            yield np.asarray(origin), selected


def moments(feature, points, stride):
    """Channel sums and squared sums at voxel centres, with bounded GPU memory."""
    # Symmetric padding and odd kernels place convolutional centres at stride * index.
    extent = np.maximum(1, np.asarray(feature.shape[2:])-1) * np.asarray(stride)
    totals = torch.zeros((2, feature.shape[1]), device=feature.device, dtype=torch.float64)
    for start in range(0, len(points), 8192):
        p = points[start:start+8192]
        grid = np.ascontiguousarray((2*p/extent-1)[:, ::-1], dtype=np.float32)
        grid = torch.from_numpy(grid).to(feature.device).view(1, 1, 1, -1, 3)
        v = F.grid_sample(feature, grid, mode="bilinear", padding_mode="border",
                          align_corners=True).reshape(feature.shape[1], -1)
        totals[0] += v.sum(1, dtype=torch.float64)
        totals[1] += v.square().sum(1, dtype=torch.float64)
    return totals


@torch.inference_mode()
def pool(volume, points, vision, device, size=WINDOW):
    coords = np.concatenate(points)
    boundary = len(points[0])
    totals = torch.zeros((3, 2, 2, 256), dtype=torch.float64, device=device)
    covered = 0
    count = 0
    for origin, selected in windows(volume.shape[2:], coords, size):
        count += 1
        covered += selected.sum()
        slices = tuple(slice(i, i+w) for i, w in zip(origin, size))
        patch = volume[(..., *slices)]
        padding = [v for n, w in reversed(list(zip(patch.shape[2:], size))) for v in (0, w-n)]
        patch = F.pad(patch, padding).to(device)
        skips = vision.UNet.encoder(patch)
        for scale, stride in enumerate(STRIDES):
            feature = getattr(vision, f"proj{scale+1}")(skips[-1-scale]).float()
            expected = (1, 256, *(w//s for w, s in zip(size, stride)))
            if tuple(feature.shape) != expected:
                raise ValueError(f"Unexpected RADAR spatial layout {feature.shape}, expected {expected}")
            for region, take in enumerate((selected[:boundary], selected[boundary:])):
                totals[scale, region] += moments(feature, points[region][take]-origin, stride)
            del feature
        del skips, patch
    if covered != len(coords):
        raise RuntimeError("Incomplete spatial coverage")
    sums = totals.cpu().numpy()
    result = np.full((3, 2, 2, 256), np.nan, dtype=np.float32)
    for i, voxel in enumerate(points):
        if len(voxel):
            mean = sums[:, i, 0]/len(voxel)
            var = sums[:, i, 1]/len(voxel) - mean**2
            result[:, i, 0] = mean
            result[:, i, 1] = np.sqrt(var.clip(min=0))
            if not np.isfinite(result[:, i]).all():
                raise ValueError("Nonfinite spatial features")
    return result, count


def load_vision(work):
    folder = work/"damo-radar/RADAR_inference"
    os.environ.update(MODEL_ROOT=str(folder.parent/"ckpt"), CONFIGS_ROOT=str(folder.parent/"ckpt"))
    sys.path.insert(0, str(folder))
    cwd = Path.cwd()
    try:
        os.chdir(folder)
        import inference_feat
        vision = inference_feat.initialize()[1].visual_encoder
        return vision.eval().requires_grad_(False)
    finally:
        os.chdir(cwd)


def extract(worker, nworkers, work, tasks):
    torch.set_num_threads(1)
    torch.cuda.set_device(worker)
    device = torch.device(f"cuda:{worker}")
    jobs = tasks[worker::nworkers]
    vision = load_vision(work)
    for j, (image, mask, dest) in enumerate(jobs):
        data = prepare(image, mask)
        if data is None:
            values = np.full((3, 2, 2, 256), np.nan, dtype=np.float32)
            sizes, count = [0, 0], 0
        else:
            volume, points = data
            values, count = pool(volume, points, vision, device)
            sizes = list(map(len, points))
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, values=values, sizes=sizes, windows=count)
        tmp.replace(dest)
        if j % 10 == 0 or j+1 == len(jobs):
            print(f"GPU {worker}: {j+1}/{len(jobs)} portal scans", flush=True)


def groups(features):
    # Layout: patient, coarse-to-fine scale, core/ring, mean/std, channel.
    return dict(tumor_mean=features[:, 2, 0, 0],
                tumor_mean_std=features[:, 2, 0].reshape(len(features), -1),
                tumor_ring=features[:, 2].reshape(len(features), -1),
                multiscale=features.reshape(len(features), -1))


def base_logits(portal, diff, matrices, cfg, y, train):
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=3000))
    probe.fit(portal[train], y[train])
    base = probe.decision_function(portal)
    pc, _, _ = local.designs(diff, matrices[0], train, int(cfg["rank"]))
    global_scores = base + pc @ rr.residual(pc[train], base[train], y[train], (cfg["phase_l2"],))
    expanded = global_scores.copy()
    for matrix, key in zip(matrices, ("local_l2", "expanded_l2")):
        ok = np.isfinite(matrix).all(1)
        valid = train[ok[train]]
        if not len(valid):
            continue
        x = np.zeros_like(matrix)
        x[ok] = StandardScaler().fit(matrix[valid]).transform(matrix[ok]).clip(-5, 5)
        w = rr.residual(x[valid], global_scores[valid], y[valid], (cfg[key],))
        expanded[ok] = global_scores[ok] + x[ok] @ w
    return global_scores, expanded


def reduce_spatial(x, train):
    good = np.isfinite(x).all(1)
    valid = train[good[train]]
    if len(valid) < 2:
        raise ValueError("Too few nonempty regions in training")
    scaler = StandardScaler().fit(x[valid])
    scaled = scaler.transform(x[good]).clip(-5, 5)
    rank = min(32, len(valid)-1)
    pca = PCA(n_components=rank, svd_solver="randomized", random_state=2023)
    pca.fit(scaler.transform(x[valid]).clip(-5, 5))
    # A missing mask gets exactly zero correction, even after centering.
    z = np.zeros((len(x), rank))
    z[good] = pca.transform(scaled)
    return valid, z


def fit_fold(portal, diff, matrices, spatial, cfg, y, tr, va, reference):
    parts = [(tr[a], tr[b]) for a, b in StratifiedKFold(5).split(tr, y[tr])]
    scores = {name: {v: [] for v in (None, *rr.LAMBDAS)} for name in MODELS[2:]}
    chosen, result = {}, {}
    for index, (a, b) in enumerate(parts+[(tr, va)]):
        final = index == len(parts)
        base, expanded = base_logits(portal, diff, matrices, cfg, y, a)
        if final:
            if not np.allclose(local.softmax(expanded[b], axis=1), reference[b], atol=1e-5):
                raise ValueError("Cannot reproduce Expanded2. Check cached features and split settings")
            result["expanded2"] = reference[b]
            result["global_pca_l2"] = local.softmax(base[b], axis=1)
        for group, x in spatial.items():
            valid, z = reduce_spatial(x, a)
            variants = [(group, base)]
            if group == "multiscale":
                variants.append(("multiscale_expanded2", expanded))
            for name, logits in variants:
                grid = scores[name]
                if final:
                    chosen[name] = max(grid, key=lambda v: np.mean(grid[v]))
                for penalty in ([chosen[name]] if final else grid):
                    test = logits[b]
                    if penalty is not None:
                        coef = rr.residual(z[valid], logits[valid], y[valid], (penalty,))
                        test = test + z[b] @ coef
                    if final:
                        result[name] = local.softmax(test, axis=1)
                    else:
                        grid[penalty].append(local.f1_score(y[b], test.argmax(1), labels=range(4),
                                                           average="macro", zero_division=0))
    return np.stack([result[name] for name in MODELS]), chosen


def inputs(args):
    work = args.work
    src, multi = work/"local_screen", work/"regions_multi"
    spec = json.loads((src/"protocol.json").read_text())
    ids, names, classes, y5, merge, x, portal, diff = rr.load_data(work, args.config)
    y = merge[y5].argmax(1)
    if (spec["mode"] != "screen" or spec["patients"] != ids.tolist() or spec["labels"] != y5.tolist()
            or spec["classes"] != classes or spec["features"] != hashlib.sha256(x.tobytes()).hexdigest()
            or len(spec["masks"]) != len(ids)):
        raise ValueError("RADAR inputs differ from local_screen")

    def table(path):
        df = pd.read_csv(path, dtype={"patient_id": str}).set_index("patient_id")
        if not df.index.is_unique or set(df.index) != set(ids):
            raise ValueError(f"Patients differ in {path}")
        return df.loc[ids]

    frame = table(multi/"expanded2/per_patient.csv")
    folds = frame.fold.to_numpy()
    reference = frame[["p_"+c for c in classes]].to_numpy(float)
    if set(folds) != set(range(5)) or not np.array_equal(frame.true, np.asarray(classes)[y]):
        raise ValueError("Invalid labels or folds")
    params = pd.read_csv(src/"fold_f1.csv").set_index("fold")
    settings = []
    for f in range(5):
        va = np.flatnonzero(folds == f)
        with np.load(multi/f"fold{f}.npz", allow_pickle=False) as saved:
            if not np.array_equal(va, saved["val"]) or not np.allclose(reference[va], saved["p"][1]):
                raise ValueError(f"Expanded2 OOF mismatch on fold {f}")
            weight = json.loads(saved["weights"].item())["expanded2"]
        settings.append(dict(params.loc[f].to_dict(), expanded_l2=weight))
    lesion = table(src/"local.csv")[list(local.FIELDS)].to_numpy(float)
    context = table(multi/"features.csv")[regions.groups(False)["expanded2"]].to_numpy(float)
    matrices = [lesion, np.column_stack((lesion, context))]
    cfg = yaml.safe_load(args.config.read_text())
    man = pd.read_csv(cfg["data"]["manifest"], dtype={"patient_id": str})
    images = rr.radar.inputs(man, names).loc[ids, "portal"]
    cache = args.out/"cache"
    tasks, signature = [], []
    for i, (path, size, stamp) in enumerate(spec["masks"]):
        mask, image = Path(path), Path(images.iloc[i]).resolve()
        f = int(folds[i])
        if (mask.stat().st_size != size or mask.stat().st_mtime_ns != stamp or
                mask.name[:-7] not in spec["splits"][f]["val"]):
            raise ValueError(f"Changed mask or incorrect fold: {mask}")
        signature.append([str(image), image.stat().st_size, image.stat().st_mtime_ns])
        tasks.append((image, mask, cache/f"{i}.npz"))
    checkpoint = work/"damo-radar/ckpt/checkpoint_radar_pretrain.pth"
    digest = hashlib.sha256()
    for p in (Path(__file__), Path(rr.__file__), Path(local.__file__), Path(regions.__file__),
              src/"protocol.json", src/"local.csv", multi/"features.csv", multi/"expanded2/per_patient.csv"):
        digest.update(p.read_bytes())
    protocol = dict(signature=signature, digest=digest.hexdigest(), settings=settings,
                    checkpoint=[checkpoint.stat().st_size, checkpoint.stat().st_mtime_ns])
    return tasks, protocol, ids, classes, folds, y, portal, diff, matrices, settings, reference


def run(args):
    tasks, spec, ids, classes, folds, y, portal, diff, matrices, settings, ref = inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = args.out/"protocol.json"
    if not protocol.exists() and any(args.out.iterdir()):
        raise ValueError("Use a fresh --out directory")
    local.protect(protocol, spec)
    (args.out/"cache").mkdir(exist_ok=True)
    pending = [job for job in tasks if not job[2].is_file()]
    print(f"Portal scans: {len(tasks)}, pending: {len(pending)}, Expanded2 macro-F1: "
          f"{local.f1_score(y, ref.argmax(1), average='macro'):.4f}", flush=True)
    if pending:
        workers = min(2, torch.cuda.device_count(), len(pending))
        if not workers:
            raise RuntimeError("CUDA required to extract uncached portal features")
        if workers == 1:
            extract(0, 1, args.work, pending)
        else:
            torch.multiprocessing.spawn(extract, args=(workers, args.work, pending), nprocs=workers)
    rows, values = [], []
    for pid, (_, _, path) in zip(ids, tasks):
        with np.load(path, allow_pickle=False) as data:
            values.append(data["values"])
            rows.append(dict(patient_id=pid, core_voxels=data["sizes"][0], ring_voxels=data["sizes"][1],
                             windows=int(data["windows"])))
    qc = pd.DataFrame(rows)
    qc.to_csv(args.out/"qc.csv", index=False)
    if not np.array_equal(qc.core_voxels.to_numpy() > 0, np.isfinite(matrices[0]).all(axis=1)):
        raise ValueError("Empty masks differ from the local radiomics baseline")
    print(f"Empty masks: {(qc.core_voxels == 0).sum()}, multiple windows: {(qc.windows > 1).sum()}")
    spatial = groups(np.stack(values).astype(float))
    oof = np.full((len(MODELS), len(ids), 4), np.nan)
    records, weights = [], []
    for f in range(5):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        p, chosen = fit_fold(portal, diff, matrices, spatial, settings[f], y, tr, va, ref)
        oof[:, va] = p
        weights.append(dict(fold=f, **chosen))
        row = {name: local.f1_score(y[va], pred.argmax(1), average="macro") for name, pred in zip(MODELS, p)}
        records.append(dict(fold=f, **row))
        print(f"[{f+1}/5] Macro-F1", {k: round(v, 4) for k, v in row.items()}, flush=True)
    pd.DataFrame(records).to_csv(args.out/"fold_f1.csv", index=False)
    (args.out/"penalties.json").write_text(json.dumps(weights, indent=2))
    regions.report(args.out, ids, classes, y, MODELS, oof, folds)
    boot = rr.bootstrap_f1(y, oof.argmax(2), 5000, 0)
    scores = [local.f1_score(y, q.argmax(1), average="macro") for q in oof]
    rows = []
    for j in range(2, len(MODELS)):
        i = 0 if j == len(MODELS)-1 else 1
        lo, hi = np.quantile(boot[:, j]-boot[:, i], [.025, .975])
        rows.append(dict(model=MODELS[j], reference=MODELS[i], delta_f1=scores[j]-scores[i], low=lo, high=hi))
    pd.DataFrame(rows).to_csv(args.out/"paired_f1.csv", index=False)
    print("Done:", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.out = (args.out or args.work/"radar_spatial").resolve()
    with threadpool_limits(limits=1):
        run(args)
