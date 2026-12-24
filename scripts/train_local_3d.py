"""Local 3D encoders on Expanded2 folds, fixed OOF masks, exploratory only.

Seven local networks and experiment 4 (ResNet10 embedding as an additive
Expanded2 logit correction). Apply that same fusion to each other network
for paired comparisons. No manual masks. Run from repo root with PYTHONPATH=.
"""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import train_radar_spatial as spatial
from scipy import ndimage
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from train_radar_spatial import local, regions, rr

PHASES = ("non_contrast", "arterial", "portal", "delayed")
NETS = ("resnet10", "resnet18", "mask", "multiscale", "difference", "core_rim", "phase_attention")
SHAPE = (32, 96, 96)
FUSION_L2 = 0.1


def save_np(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(path)


def resize(arr, mode):
    x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 1, 0), dtype=np.float32))
    return F.interpolate(x[None, None], size=SHAPE, mode=mode)[0, 0].numpy()


def extract(paths, mask):
    import SimpleITK as sitk

    ct, lab = nib.load(paths["portal"]), nib.load(mask)
    if (
        len(ct.shape) != 3
        or ct.shape != lab.shape
        or not np.allclose(ct.affine, lab.affine, atol=1e-3, rtol=0)
    ):
        raise ValueError(f"Portal/mask geometry mismatch: {mask}")
    spacing = nib.affines.voxel_sizes(ct.affine)
    if ct.header.get_xyzt_units()[0] not in ("mm", "unknown") or not np.all(spacing > 0):
        raise ValueError("Expected spacing in mm")
    raw = np.asarray(lab.dataobj)
    if not ((raw == 0) | (raw == 1)).all():
        raise ValueError(f"Nonbinary OOF mask: {mask}")
    labels, count = ndimage.label(raw, structure=np.ones((3, 3, 3), bool))
    if not count:
        return None, {"status": "empty"}
    main = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    del labels, raw
    bounds = ndimage.find_objects(main.astype(np.uint8), max_label=1)[0]
    lo, hi = np.array([(s.start, s.stop) for s in bounds]).T

    def limits(mm):
        pad = np.ceil(mm / spacing).astype(int)
        return np.maximum(0, lo - pad), np.minimum(ct.shape, hi + pad)

    a, b = limits(24)
    c, d = limits(6)
    crop = tuple(map(slice, a, b))
    near = tuple(map(slice, c - a, d - a))
    lesion = main[crop]
    qc = {"status": "ok", "voxels": int(lesion.sum())}
    fixed = sitk.ReadImage(str(paths["portal"]), sitk.sitkFloat32)
    views = {}
    for p in PHASES:
        if p == "portal":
            v = np.asarray(ct.dataobj[crop], dtype=np.float32)
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite portal CT")
        else:
            try:
                v = regions.align(fixed, str(paths[p]), crop, lesion, qc, p)
            except (RuntimeError, ValueError) as exc:
                if (
                    "registration outside" not in str(exc)
                    and "incomplete ROI" not in str(exc)
                    and not isinstance(exc, RuntimeError)
                ):
                    raise
                return None, dict(qc, status="registration_failed", phase=p, reason=str(exc)[:400])
        # Outside the moving scan use the low end of the CT window.
        v = (np.clip(np.nan_to_num(v, nan=-200.0), -200, 350) - 75) / 275
        views[p] = (resize(v[near], "trilinear"), resize(v, "trilinear"))
    m = lesion[near]
    depth = ndimage.distance_transform_edt(np.pad(m, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    inner = resize(m & (depth > 2.000001), "nearest")
    rim = resize(m & (depth <= 2.000001), "nearest")
    if not (inner + rim).any():
        return None, dict(qc, status="lost_on_resize")
    qc.update(has_inner=bool(inner.any()), has_rim=bool(rim.any()))
    return np.stack([*(views[p][0] for p in PHASES), *(views[p][1] for p in PHASES), inner, rim]).astype(
        np.float16
    ), qc


def prepare(args, tasks, ids):
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    cfg = local.yaml.safe_load(args.config.read_text())
    table = rr.radar.inputs(
        pd.read_csv(cfg["data"]["manifest"], dtype={"patient_id": str}), cfg["classifier"]["class_names"]
    ).loc[ids]
    cache = args.out / "cache"
    cache.mkdir(exist_ok=True)
    rows, files = [], []
    for i, (portal, mask, _) in enumerate(tasks):
        paths = {p: Path(table.iloc[i][p]).resolve() for p in PHASES}
        if paths["portal"] != portal.resolve():
            raise ValueError("Portal path mismatch")

        def stamp(p):
            return [str(p), p.stat().st_size, p.stat().st_mtime_ns]

        sig = [stamp(p) for p in (*paths.values(), mask)]
        dest = cache / f"{i}.npy"
        meta = cache / f"{i}.json"
        if meta.exists():
            row = json.loads(meta.read_text())
            if sig != row["sources"] or row["patient_id"] != ids[i]:
                raise ValueError("Inputs changed. Choose a new --out")
        if not meta.exists() or (row["status"] == "ok" and not dest.exists()):
            x, qc = extract(paths, mask)
            row = dict(patient_id=ids[i], sources=sig, **qc)
            if x is not None:
                with dest.with_suffix(".tmp").open("wb") as f:
                    np.save(f, x, allow_pickle=False)
                dest.with_suffix(".tmp").replace(dest)
            meta.with_suffix(".tmp").write_text(json.dumps(row))
            meta.with_suffix(".tmp").replace(meta)
        files.append(dest)
        rows.append({k: v for k, v in row.items() if k != "sources"})
        if (i + 1) % 10 == 0 or i + 1 == len(ids):
            print(f"ROI {i + 1}/{len(ids)}", flush=True)
    qc = pd.DataFrame(rows)
    qc.to_csv(args.out / "qc.csv", index=False)
    print("ROI status", qc.status.value_counts().to_dict(), flush=True)
    return files, qc.status.to_numpy() == "ok"


class Crops(Dataset):
    def __init__(self, files, idx, wide):
        self.files, self.idx, self.wide = files, idx, wide

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        x = np.load(self.files[self.idx[j]], mmap_mode="r", allow_pickle=False)
        return torch.from_numpy(x.copy() if self.wide else np.concatenate((x[:4], x[8:])))


class Block(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(a, b, 3, stride, 1, bias=False),
            nn.GroupNorm(4, b),
            nn.ReLU(),
            nn.Conv3d(b, b, 3, 1, 1, bias=False),
            nn.GroupNorm(4, b),
        )
        self.skip = nn.Identity() if a == b and stride == 1 else nn.Conv3d(a, b, 1, stride, bias=False)

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class Encoder(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        channels = {"mask": 5, "difference": 7, "phase_attention": 1}.get(name, 4)
        layers = [
            nn.Conv3d(channels, 16, (3, 5, 5), (1, 2, 2), (1, 2, 2), bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool3d(2),
        ]
        a = 16
        for b in (16, 32, 64, 128):
            layers.append(Block(a, b, 1 if a == b else 2))
            if name == "resnet18":
                layers.append(Block(b, b, 1))
            a = b
        self.backbone = nn.Sequential(*layers, nn.AdaptiveAvgPool3d(1), nn.Flatten())
        if name == "phase_attention":
            self.phase = nn.Parameter(torch.randn(4, 128) * 0.02)
            self.attn = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(256 if name in ("multiscale", "core_rim") else 128, 4)
        )

    def forward(self, x):
        p = x[:, :4]
        if self.name == "phase_attention":
            h = self.backbone(p.flatten(0, 1).unsqueeze(1)).reshape(len(p), 4, -1)
            h = (h * torch.softmax(self.attn(h + self.phase), dim=1)).sum(1)
        elif self.name in ("multiscale", "core_rim"):
            if self.name == "multiscale":
                views = (p, x[:, 4:8])
            else:
                views = tuple((p + 1) * x[:, i : i + 1] - 1 for i in (4, 5))
            h = torch.cat(self.backbone(torch.cat(views)).chunk(2), dim=1)
        else:
            if self.name == "mask":
                p = torch.cat((p, x[:, 4:6].sum(1, keepdim=True)), 1)
            elif self.name == "difference":
                p = torch.cat((p, p[:, 1:] - p[:, :-1]), 1)
            h = self.backbone(p)
        return self.head(h), h


def batches(args, files, idx, name, shuffle=False):
    return DataLoader(
        Crops(files, idx, name == "multiscale"),
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=args.device == "cuda",
    )


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    outputs = [model(x.to(device, dtype=torch.float32, non_blocking=True)) for x in loader]
    return tuple(torch.cat(arr).cpu().numpy() for arr in zip(*outputs))


def augment(x):
    for axis in (3, 4):
        if random.random() < 0.5:
            x = x.flip(axis)
    images = x[:, :-2]
    shift = torch.randn(len(x), 1, 1, 1, 1, device=x.device) * 0.04
    images.add_(shift).clamp_(-1, 1)
    return x


def train(args, files, name, y, fit, stop, train, val, base, seed, folder):
    device = args.device
    torch.manual_seed(seed)
    net = Encoder(name).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    amp = device == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # Keep indices and images together when shuffling.
    dataset = Crops(files, fit, name == "multiscale")
    loader = DataLoader(
        Labelled(dataset, y[fit]),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=amp,
    )
    dev = batches(args, files, stop, name)
    best, chosen, start = -1.0, 0, 1
    best_file, last = folder / "best.pt", folder / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        best, chosen, start = state["best"], state["chosen"], state["epoch"] + 1
        del state
        print("Resuming", folder, start)
    for epoch in range(start, args.epochs + 1):
        if epoch - 1 - chosen >= args.patience:
            break
        random.seed(seed + epoch)
        torch.manual_seed(seed + epoch)
        net.train()
        total = 0.0
        for x, target in loader:
            x = augment(x.to(device, dtype=torch.float32, non_blocking=True))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=amp):
                logits, _ = net(x)
                loss = F.cross_entropy(logits, target.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {folder}")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(x)
        logits, _ = infer(net, dev, device)
        score = float(
            f1_score(y[stop], logits.argmax(1), labels=range(4), average="macro", zero_division=0)
        )
        if score > best:
            best, chosen = score, epoch
            atomic_save(net.state_dict(), best_file)
        atomic_save(
            {
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "best": best,
                "chosen": chosen,
                "epoch": epoch,
            },
            last,
        )
        print(
            f"{folder.parent.name}/{name} epoch {epoch} loss {total / len(fit):.4f} inner F1 {score:.4f} best {best:.4f} @{chosen}",
            flush=True,
        )
    del loader, dev
    net.load_state_dict(torch.load(best_file, map_location=device, weights_only=True))
    logits, h = infer(net, batches(args, files, np.r_[train, val], name), device)
    # Refit only the additive local correction. Never use outer OOF scores as training inputs.
    n = len(train)
    scaler_h = StandardScaler().fit(h[:n])
    z = scaler_h.transform(h).astype(float).clip(-5, 5)
    w = rr.residual(z[:n], base[train], y[train], (FUSION_L2,))
    return {
        "local": softmax(logits[n:].astype(float), axis=1),
        "fused": softmax(base[val] + z[n:] @ w, axis=1),
        "val": val,
        "chosen": chosen,
        "mean": scaler_h.mean_,
        "scale": scaler_h.scale_,
        "weights": w,
    }


class Labelled(Dataset):
    def __init__(self, data, y):
        self.data, self.y = data, y

    def __len__(self):
        return len(self.data)

    def __getitem__(self, j):
        return self.data[j], int(self.y[j])


def atomic_save(state, dest):
    tmp = dest.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(dest)


def split(folds, ok, y, f, seed):
    train = np.flatnonzero(ok & (folds != f))
    val = np.flatnonzero(ok & (folds == f))
    if np.bincount(y[train], minlength=4).min() < 2 or not len(val):
        raise ValueError(f"Insufficient usable patients for fold {f}, inspect qc.csv")
    fit, stop = train_test_split(train, test_size=0.2, stratify=y[train], random_state=seed + f)
    return fit, stop, train, val


def run(args):
    tasks, spec, ids, classes, folds, y, portal, diff, matrices, settings, ref = spatial.inputs(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "protocol.json").exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh --out")
    spec.update(
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        batch=args.batch_size,
        amp=args.device == "cuda" and not args.no_amp,
    )
    local.protect(out / "protocol.json", spec)
    files, ok = prepare(args, tasks, ids)
    if args.prepare_only:
        return
    predictions = {"expanded2": ref}
    for name in args.models:
        predictions[name] = ref.copy()
        predictions["expanded2_" + name] = ref.copy()
    scores = []
    for f, cfg in enumerate(settings):
        fit, stop, tr, va = split(folds, ok, y, f, args.seed)
        outer = np.flatnonzero(folds != f)
        _, base = spatial.base_logits(portal, diff, matrices, cfg, y, outer)
        np.testing.assert_allclose(
            softmax(base[folds == f], axis=1), ref[folds == f], atol=1e-6, rtol=1e-5
        )
        np.testing.assert_array_equal(base[folds == f].argmax(1), ref[folds == f].argmax(1))
        root = out / f"fold{f}"
        root.mkdir(exist_ok=True)
        (root / "split.json").write_text(
            json.dumps(
                {
                    "fit": ids[fit].tolist(),
                    "early_stop": ids[stop].tolist(),
                    "validation": ids[va].tolist(),
                    "fallback": ids[(folds == f) & ~ok].tolist(),
                }
            )
        )
        print(
            f"Fold {f} replay OK: fit {len(fit)}, inner {len(stop)}, outer usable {len(va)}", flush=True
        )
        for name in args.models:
            folder = root / name
            folder.mkdir(exist_ok=True)
            dest = folder / "result.npz"
            if not dest.exists():
                save_np(
                    dest,
                    **train(args, files, name, y, fit, stop, tr, va, base, args.seed + 1000 * f, folder),
                )
            with np.load(dest, allow_pickle=False) as result:
                np.testing.assert_array_equal(va, result["val"])
                predictions[name][va] = result["local"]
                predictions["expanded2_" + name][va] = result["fused"]
            print("Finished", folder, flush=True)
        ix = folds == f
        row = {
            k: float(f1_score(y[ix], p[ix].argmax(1), labels=range(4), average="macro", zero_division=0))
            for k, p in predictions.items()
        }
        scores.append(dict(fold=f, **row))
        print(f"Fold {f} macro-F1", row, flush=True)
    report = out if tuple(args.models) == NETS else out / ("subset_" + "_".join(args.models))
    report.mkdir(exist_ok=True)
    pd.DataFrame(scores).to_csv(report / "fold_f1.csv", index=False)
    probs = np.stack(list(predictions.values()))
    print("Full cohort: Expanded2 fallback on unavailable local crops", int((~ok).sum()))
    regions.report(report, ids, classes, y, list(predictions), probs, folds)
    if not ok.all():
        sub = report / "usable_only"
        sub.mkdir(exist_ok=True)
        print("Usable crops only", int(ok.sum()))
        regions.report(sub, ids[ok], classes, y[ok], list(predictions), probs[:, ok], folds[ok])
    print("Done", report)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--models", nargs="+", choices=NETS, default=NETS)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    args.out = args.out or args.work / "local_3d"
    if (
        min(args.epochs, args.patience, args.batch_size) < 1
        or args.workers < 0
        or len(set(args.models)) != len(args.models)
    ):
        parser.error("Invalid training parameters or duplicate models")
    if not args.prepare_only and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu for a smoke test.")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
