"""Combine saved DoRA (without SupCon) with portal lesion + expanded 2 mm radiomics.
Exploratory five-fold screen on the same fixed masks as regions_multi.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import train_radar_dora as dora
import train_radar_regions as regions
from train_radar_regions import local, rr

MODELS = ("expanded2", "dora", "ensemble50", "dora_pca_l2", "dora_pca_expanded2",
          "dora_mlp_expanded2")


def aligned(path, ids):
    frame = pd.read_csv(path, dtype={"patient_id": str}).set_index("patient_id")
    if not frame.index.is_unique or set(frame.index) != set(ids):
        raise ValueError(f"Duplicate or mismatched patients in {path}")
    return frame.loc[ids]


def load_inputs(work):
    root, src, multi = work/"dora_supcon", work/"local_screen", work/"regions_multi"
    spec = json.loads((root/"protocol.json").read_text())
    ids, classes = spec["patients"], spec["classes"]
    y, folds = np.array(spec["y"]), np.array(spec["folds"])
    if len(set(ids)) != len(ids) or set(folds) != set(range(5)) or spec["phases"] != list(rr.radar.PHASES):
        raise ValueError("Expected unique patient IDs and four-phase RADAR with five folds")
    old = json.loads((src/"protocol.json").read_text())
    if old["mode"] != "screen" or old["patients"] != ids or old["classes"] != classes:
        raise ValueError("local_screen cohort changed")
    if json.loads((multi/"protocol.json").read_text())["mode"] != "multi":
        raise ValueError("Expected regions_multi")
    reference = []
    for path in (multi/"expanded2", root/"dora"):
        df = aligned(path/"per_patient.csv", ids)
        p = df[["p_"+c for c in classes]].to_numpy(float)
        if (not np.array_equal(df.fold, folds) or not np.array_equal(df.true, np.array(classes)[y])
                or not np.allclose(p.sum(1), 1) or (p < 0).any()
                or not np.array_equal(df.pred, np.array(classes)[p.argmax(1)])):
            raise ValueError(f"Mismatched folds, labels or probabilities in {path}")
        reference.append(p)
    reference.append((reference[0]+reference[1])/2)
    lesion = aligned(src/"local.csv", ids)[list(local.FIELDS)]
    context = aligned(multi/"features.csv", ids)[regions.groups(False)["expanded2"]]
    params = pd.read_csv(src/"fold_f1.csv").set_index("fold", verify_integrity=True)
    matrices = [lesion.to_numpy(float), np.column_stack((lesion, context)).astype(float)]
    settings = []
    for f in range(5):
        va = np.flatnonzero(folds == f)
        with np.load(multi/f"fold{f}.npz", allow_pickle=False) as saved:
            if not np.array_equal(saved["val"], va) or not np.allclose(saved["p"][1], reference[0][va]):
                raise ValueError(f"Expanded2 checkpoint mismatch in fold {f}")
            weight = json.loads(saved["weights"].item())["expanded2"]
        settings.append(dict(params.loc[f].to_dict(), expanded_l2=weight))
    return spec, np.stack(reference), matrices, settings


@torch.inference_mode()
def replay(checkpoint, spec, files, reference, va, device, batch):
    """Use exactly one outer-fold adapter for ALL patients in this fold."""
    saved = dora.read(checkpoint)
    if saved["epoch"] != spec["epochs"]:
        raise ValueError(f"Incomplete DoRA checkpoint {checkpoint}")
    state = saved["state"]
    tail = dora.LiverTail([320, 320, 256])
    model = dora.Classifier(tail, state["mean"], state["std"], spec["rank"])
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    vectors, logits = [], []
    for start in range(0, len(files), batch):
        idx = np.arange(start, min(start+batch, len(files)))
        data = dora.batch_input(files, None, idx, True, device)
        z = model.tail(*data).reshape(len(idx), 4, 256)
        h = model.shared(((z-model.mean)/model.std).flatten(1))
        vectors.append(z.cpu().numpy())
        logits.append(model.classifier(h).cpu().numpy())
    vectors = np.concatenate(vectors).astype(float)
    logits = np.concatenate(logits).astype(float)
    if not np.isfinite(vectors).all() or not np.isfinite(logits).all():
        raise ValueError(f"Invalid DoRA output from {checkpoint}")
    error = np.max(np.abs(softmax(logits[va], axis=1) - reference[va]))
    if error > 1e-4:
        raise ValueError(f"DoRA OOF replay mismatch ({error:.6g}): {checkpoint}")
    return vectors, logits, error


def fit_heads(vectors, logits, y, tr, va, matrices, cfg):
    """Transfer fixed, train-selected Expanded2 hyperparameters. Refit all transforms and heads."""
    phases = dict(zip(rr.radar.PHASES, vectors.transpose(1, 0, 2)))
    portal = phases["portal"]
    diff = np.stack([phases[p]-portal for p in rr.fusion.EXTRA], 1)
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=3000))
    probe.fit(portal[tr], y[tr])
    base = probe.decision_function(portal)
    rank = int(cfg["rank"])
    pc, _, _ = local.designs(diff, matrices[0], tr, rank)
    w = rr.residual(pc[tr], base[tr], y[tr], (cfg["phase_l2"],))
    pca = base + pc @ w

    def with_local(scores):
        # Missing context falls back to lesion only. Empty masks retain image-only predictions.
        pred = softmax(scores[va], axis=1)
        for matrix, key in zip(matrices, ("local_l2", "expanded_l2")):
            valid = np.isfinite(matrix).all(1)
            a = tr[valid[tr]]
            b = va[valid[va]]
            if not len(a) or not len(b):
                continue
            scaler = StandardScaler().fit(matrix[a])
            train_x = scaler.transform(matrix[a]).clip(-5, 5)
            test_x = scaler.transform(matrix[b]).clip(-5, 5)
            coef = rr.residual(train_x, scores[a], y[a], (cfg[key],))
            pred[valid[va]] = softmax(scores[b]+test_x @ coef, axis=1)
        return pred

    return np.stack([softmax(pca[va], axis=1), with_local(pca), with_local(logits)])


def worker(index, workers, args, data):
    spec, refs, matrices, settings = data
    y, folds = np.asarray(spec["y"]), np.asarray(spec["folds"])
    device = torch.device("cpu" if args.cpu else f"cuda:{index}")
    torch.set_num_threads(1)
    if not args.cpu:
        torch.cuda.set_device(index)
    files = [args.work/"dora_tokens_v1"/name for name in spec["files"]]
    files = [files[i:i+4] for i in range(0, len(files), 4)]
    with threadpool_limits(limits=1):
        for f in range(index, 5, workers):
            dest = args.out/f"fold{f}.npz"
            if dest.exists():
                print(f"{device} fold {f}: resume", flush=True)
                continue
            tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            checkpoint = args.work/f"dora_supcon/dora/fold{f}/last.pt"
            print(f"{device} fold {f}: extracting DoRA embeddings", flush=True)
            vectors, logits, error = replay(checkpoint, spec, files, refs[1], va, device, args.batch)
            p = fit_heads(vectors, logits, y, tr, va, matrices, settings[f])
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, val=va, prob=p, replay_error=error)
            tmp.replace(dest)
            print(f"{device} fold {f}: replay error {error:.2g}, macro-F1",
                  {m: round(local.f1_score(y[va], q.argmax(1), average="macro"), 4)
                   for m, q in zip(MODELS[3:], p)}, flush=True)


def run(args):
    args.work = args.work.resolve()
    data = load_inputs(args.work)
    spec, refs, matrices, settings = data
    ids, classes = spec["patients"], spec["classes"]
    y, folds = np.array(spec["y"]), np.array(spec["folds"])
    print(f"Matched {len(ids)} patients. Preliminary OOF macro-F1:", flush=True)
    for name, p in zip(MODELS, refs):
        print(f"  {name}: {local.f1_score(y, p.argmax(1), average='macro'):.4f}", flush=True)
    if args.preview:
        return
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError("No CUDA devices. Use --cpu for CPU replay.")
    if len(spec["files"]) != len(ids)*4:
        raise ValueError("Expected four token files per patient")
    args.out = args.out or args.work/"dora_expanded2"
    args.out.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    for source in (__file__, dora.__file__, local.__file__, rr.__file__, regions.__file__,
                   Path(__file__).with_name("radar_dora_tokens.py")):
        digest.update(Path(source).read_bytes())
    for array in [refs, *matrices]:
        digest.update(array.tobytes())
    for f in range(5):
        digest.update((args.work/f"dora_supcon/dora/fold{f}/last.pt").read_bytes())
    for name in spec["files"]:
        path = args.work/"dora_tokens_v1"/name
        stat = path.stat()
        digest.update(f"{name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    protocol = args.out/"protocol.json"
    if not protocol.exists() and any(args.out.iterdir()):
        raise ValueError("Choose a new --out")
    local.protect(protocol, dict(source=spec, settings=settings, digest=digest.hexdigest()))
    count = 1 if args.cpu else min(2, torch.cuda.device_count())
    if count == 1:
        worker(0, 1, args, data)
    else:
        torch.multiprocessing.spawn(worker, args=(count, args, data), nprocs=count)
    probs = np.full((len(MODELS), len(y), 4), np.nan)
    probs[:3] = refs
    scores = []
    for f in range(5):
        va = np.flatnonzero(folds == f)
        with np.load(args.out/f"fold{f}.npz", allow_pickle=False) as record:
            if not np.array_equal(record["val"], va):
                raise ValueError(f"Wrong patients in fold {f}")
            probs[3:, va] = record["prob"]
        for name, p in zip(MODELS, probs):
            m = rr.metrics.cls_metrics(y[va], p[va].argmax(1), p[va], 4)
            scores.append(dict(fold=f, model=name, **{k: m[k] for k in rr.metrics.SUMMARY_KEYS}))
    pd.DataFrame(scores).to_csv(args.out/"fold_metrics.csv", index=False)
    regions.report(args.out, ids, classes, y, MODELS, probs, folds)
    boot = rr.bootstrap_f1(y, probs.argmax(2), 5000, 0)
    f1 = [local.f1_score(y, p.argmax(1), average="macro") for p in probs]
    rows = []
    for j in range(2, len(MODELS)):
        for i in ([0, 1, 3] if j == 4 else [0, 1]):
            lo, hi = np.quantile(boot[:, j]-boot[:, i], [.025, .975])
            rows.append(dict(model=MODELS[j], reference=MODELS[i], delta_f1=f1[j]-f1[i], low=lo, high=hi))
    pd.DataFrame(rows).to_csv(args.out/"paired_f1.csv", index=False)
    print("Done:", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--preview", action="store_true", help="Only evaluate the 50/50 probability ensemble")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Positive batch size required")
    run(args)
