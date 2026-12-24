"""Refit Expanded2 on each fold's fine-tuned RADAR features without updating RADAR."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import expanded2
import train_radar_last_block as lb
from train_radar_spatial import inputs, local, regions, rr

NAMES = ["expanded2", "last_block", "last_block_refit"]


def digest(paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(Path(path).read_bytes())
    return h.hexdigest()


def save_npz(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def adapted_features(portal, diff, change):
    """Use the same full precision anchor and fp16 replay correction as last_block."""
    p = change[:, lb.PHASES.index("portal")]
    others = change[:, [lb.PHASES.index(phase) for phase in rr.fusion.EXTRA]]
    return portal + p, diff + others - p[:, None]


@torch.no_grad()
def extract_changes(blocks, tail, paths, device):
    records = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    original = torch.stack([r["original"] for r in records]).to(device)
    changes = torch.stack([lb.encode(b, tail, records, device) - original for b in blocks])
    if not torch.isfinite(changes).all():
        raise ValueError("Nonfinite adapted embeddings")
    return changes.cpu().numpy().reshape(len(blocks), -1, len(lb.PHASES), 256)


def changes_for_all(args, source, checkpoints, n):
    cache = Path(source.get("cache_source", args.source))/"cache"
    chunks = args.out/"changes"
    chunks.mkdir(exist_ok=True)
    deltas = np.empty((5, n, len(lb.PHASES), 256), dtype=np.float32)
    blocks = []
    for start in range(0, n, args.batch):
        end = min(n, start+args.batch)
        dest = chunks/f"{start}.npz"
        if not dest.exists():
            if not blocks:
                print(f"Reusing stage 5 from {cache}", flush=True)
                # Empty job list loads only the architecture and frozen tail.
                initial, tail = lb.prepare(args.work, [], cache)
                for checkpoint in checkpoints:
                    block = copy.deepcopy(initial).eval().requires_grad_(False)
                    block.load_state_dict(checkpoint["block"], strict=True)
                    blocks.append(block)
                del initial
                torch.cuda.empty_cache()
            paths = [cache/f"{i}_{phase}.pt" for i in range(start, end) for phase in lb.PHASES]
            save_npz(dest, delta=extract_changes(blocks, tail, paths, "cuda"))
        with np.load(dest, allow_pickle=False) as saved:
            chunk = saved["delta"]
            if chunk.shape != deltas[:, start:end].shape or not np.isfinite(chunk).all():
                raise ValueError(f"Invalid chunk {dest}")
            deltas[:, start:end] = chunk
        if start % (10*args.batch) == 0 or end == n:
            print(f"Embeddings: {end}/{n} patients, all five blocks", flush=True)
    return deltas


def refit_fold(f, folds, y, portal, diff, matrices, cfg, change, original, checkpoint, ref):
    va = np.flatnonzero(folds == f)
    tr = np.flatnonzero(folds != f)
    np.testing.assert_array_equal(checkpoint["indices"].numpy(), va)
    p, d = adapted_features(portal, diff, change.astype(float))
    validation = [m[va] for m in matrices]
    fixed = expanded2.predict_head(original, portal[va], diff[va], validation)
    np.testing.assert_allclose(fixed, ref[va], atol=1e-5, rtol=1e-5)
    replay = expanded2.predict_head(original, p[va], d[va], validation)
    old = checkpoint["pred"].numpy()
    np.testing.assert_allclose(replay, old, atol=2e-4, rtol=1e-5)
    np.testing.assert_array_equal(replay.argmax(1), old.argmax(1))
    # Fit on sliced arrays so no validation row can enter scaling, PCA or any head.
    state = expanded2.fit_head(p[tr], d[tr], [m[tr] for m in matrices],
                               cfg, y[tr], np.arange(len(tr)))
    pred = expanded2.predict_head(state, p[va], d[va], validation)
    return va, old, pred, state


def run(args):
    _, protocol, ids, classes, folds, y, portal, diff, matrices, settings, ref = inputs(args)
    previous = args.source/"protocol.json"
    source = json.loads(previous.read_text())
    for key, value in protocol.items():
        if source.get(key) != value:
            raise ValueError(f"Different Expanded2 inputs: {key}")
    heads = [args.work/"expanded2"/f"head_{f}.npz" for f in range(5)]
    if source["code"] != digest([lb.__file__, lb.tokens.__file__, expanded2.__file__, *heads]):
        raise ValueError("Last Block code or exported Expanded2 heads changed")
    paths = [args.source/f"fold{f}.pt" for f in range(5)]
    checkpoints = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    for f, checkpoint in enumerate(checkpoints):
        np.testing.assert_array_equal(checkpoint["indices"].numpy(), np.flatnonzero(folds == f))
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out/"protocol.json").exists() and any(args.out.iterdir()):
        raise ValueError("Choose a fresh output directory")
    protocol.update(batch=args.batch, refit=digest([__file__, previous, *paths]))
    local.protect(args.out/"protocol.json", protocol)
    print(f"Verified {len(ids)} patients and 5 checkpoints. RADAR weights frozen.", flush=True)
    changes = changes_for_all(args, source, checkpoints, len(ids))
    probs = np.full((3, len(ids), len(classes)), np.nan)
    probs[0] = ref
    for f, path in enumerate(heads):
        with np.load(path, allow_pickle=False) as original:
            va, old, pred, state = refit_fold(f, folds, y, portal, diff, matrices, settings[f],
                                              changes[f], original, checkpoints[f], ref)
        probs[1, va], probs[2, va] = old, pred
        save_npz(args.out/f"head_{f}.npz", **state)
        print(f"Fold {f} replay OK, macro-F1:", {
            name: round(local.f1_score(y[va], p[va].argmax(1), average="macro"), 4)
            for name, p in zip(NAMES, probs)}, flush=True)
    regions.report(args.out, ids, classes, y, NAMES, probs, folds)
    extra = args.out/"vs_last_block"
    extra.mkdir(exist_ok=True)
    regions.report(extra, ids, classes, y, NAMES[1:], probs[1:], folds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.source = (args.source or args.work/"last_block_v2").resolve()
    args.out = (args.out or args.work/"last_block_refit").resolve()
    if args.batch < 1:
        parser.error("Expected a positive patient batch size")
    with threadpool_limits(limits=1):
        run(args)
