"""Fine-tune only stage 6 of RADAR through the fixed four-phase Expanded2 heads."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

import expanded2
import radar_dora_tokens as tokens
import train_radar_spatial as spatial

PHASES = expanded2.radar.PHASES


class Capture(tokens.Capture):
    """Keep the full stage-5 grid. Liver token selection stays fixed across updates."""
    def attention(self, module, args, output):
        if not torch.equal(args[0].reshape(-1), self.query):
            return
        grid = self.pending[1][0]
        fine = self.pending[2][0].flatten(1).T[self.select[2]]
        record = dict(grid=grid.half(), coarse=self.select[0], middle=self.select[1],
                      fine=fine.half())
        self.records.append((tokens.plain(output[0].detach().flatten().float().cpu()),
                             {k: tokens.plain(v).cpu().clone() for k,v in record.items()}))


def encode(block, tail, records, device):
    # Keep the native grid and token masks. Padding before convolutions would
    # alter boundary features. Restore patient/phase order before fusion.
    buckets = {}
    for i, record in enumerate(records):
        buckets.setdefault(record["grid"].shape, []).append(i)
    order = [i for group in buckets.values() for i in group]
    outputs = [_encode_same_shape(block, tail, [records[i] for i in group], device)
               for group in buckets.values()]
    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs).index_select(0, torch.tensor(order, device=device).argsort())


def _encode_same_shape(block, tail, records, device):
    grids = torch.stack([r["grid"] for r in records]).to(device, dtype=torch.float32)
    coarse = block(grids).flatten(2).transpose(1, 2)
    middle = grids.flatten(2).transpose(1, 2)
    scales, masks = [], []
    for features, key in ((coarse, "coarse"), (middle, "middle"), (None, "fine")):
        if features is None:
            group = [r[key].to(device, dtype=torch.float32) for r in records]
        else:
            group = [x[r[key].to(device)] for x, r in zip(features, records)]
        batch = torch.nn.utils.rnn.pad_sequence(group, batch_first=True)
        scales.append(batch)
        lengths = torch.tensor(list(map(len, group)), device=device)
        masks.append(torch.arange(batch.size(1), device=device)[None] < lengths[:, None])
    return tail(scales, torch.cat(masks, 1))


@torch.no_grad()
def prepare(work, jobs, cache):
    folder = work/"damo-radar/RADAR_inference"
    os.environ.update(MODEL_ROOT=str(folder.parent/"ckpt"), CONFIGS_ROOT=str(folder.parent/"ckpt"))
    sys.path.insert(0, str(folder))
    import inference_feat as radar

    cwd = Path.cwd()
    os.chdir(folder)
    try:
        init = radar.initialize()
        model = init[1].eval().requires_grad_(False)
        stages = model.visual_encoder.UNet.encoder.stages
        if len(stages) != 6:
            raise ValueError("Expected six RADAR encoder stages")
        block = copy.deepcopy(stages[-1]).float().cuda().eval()
        tail = tokens.LiverTail.from_radar(model).cuda().eval()
        pending = [(p,d,q) for p,d,q in jobs if not d.exists()]
        print(f"Stage 5 cache: {len(jobs)-len(pending)}/{len(jobs)} ready")
        capture = Capture(model)
        try:
            for start in range(0, len(pending), 4):
                group = pending[start:start+4]
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    scans = Path(tmp)/"scans"
                    scans.mkdir()
                    for j, (src, _, _) in enumerate(group):
                        img = nib.load(src)
                        transform = nib.orientations.ornt_transform(
                            nib.orientations.io_orientation(img.affine),
                            nib.orientations.axcodes2ornt(("L", "A", "S")))
                        nib.save(img.as_reoriented(transform), scans/f"{j}.nii.gz")
                    radar.inference(init, str(scans), tmp, "lastblock")
                    # Only the just-generated upstream file inside this private temp directory.
                    results = torch.load(Path(tmp)/"RADAR_organ_feats_lastblock.pt",
                                         map_location="cpu", weights_only=False)
                    for j, (src, dest, expected) in enumerate(group):
                        q = torch.as_tensor(results[f"{j}.nii.gz"]["肝"]["query"]).float().flatten()
                        record = capture.take(q)
                        replay = encode(block, tail, [record], "cuda")[0].cpu()
                        similarity = F.cosine_similarity(replay, torch.tensor(expected).float(), dim=0)
                        if not (similarity >= .9999):
                            raise ValueError(f"Frozen RADAR mismatch {src}: {similarity}")
                        record["original"] = replay.clone()
                        tokens.save_atomic(record, dest)
                    if capture.records:
                        raise ValueError("Unmatched liver windows")
                print(f"Cached {start+len(group)}/{len(pending)} pending scans")
        finally:
            capture.close()
        return block, tail
    finally:
        os.chdir(cwd)


def linear_map(head):
    """Exact derivative of the fixed linear Expanded2 logits by phase and feature."""
    weights = np.zeros((len(PHASES), 256, 4))
    portal = PHASES.index("portal")
    weights[portal] = head["coef"]/head["std"][:, None]
    delta = (head["components"].T @ head["phase"])/head["dstd"][:, None]
    for phase, w in zip(spatial.rr.fusion.EXTRA, delta.reshape(3, 256, 4)):
        weights[PHASES.index(phase)] = w
        weights[portal] -= w
    return weights


def scores(block, tail, files, indices, baseline, weights):
    records = [torch.load(path, weights_only=True, map_location="cpu")
               for i in indices for path in files[i]]
    original = torch.stack([r["original"] for r in records]).to(weights.device)
    current = encode(block, tail, records, weights.device)
    # Anchor to the full precision Expanded2 prediction to cancel fp16 cache rounding.
    change = (current-original).reshape(len(indices), len(PHASES), 256)
    return baseline[indices] + torch.einsum("bpd,pdc->bc", change, weights)


def fit(args, f, initial, tail, files, y, tr, va, p, w):
    torch.manual_seed(args.seed+f)
    rng = np.random.default_rng(args.seed+f)
    # Eval mode freezes BatchNorm running statistics, not gradients.
    block = copy.deepcopy(initial).requires_grad_(True).eval()
    optimizer = torch.optim.AdamW(block.parameters(), lr=args.lr, weight_decay=.01)
    baseline = torch.tensor(np.log(p), device="cuda", dtype=torch.float32)
    weights = torch.tensor(w, device="cuda", dtype=torch.float32)
    labels = torch.tensor(y, device="cuda", dtype=torch.long)
    print(f"Fold {f}: {len(tr)} train, {len(va)} validation, "
          f"{sum(t.numel() for t in block.parameters()):,} trainable parameters")
    def forward(batch):
        return scores(block, tail, files, batch, baseline, weights)
    with torch.no_grad():
        check = va[:args.batch]
        np.testing.assert_allclose(forward(check).softmax(1).cpu().numpy(), p[check], atol=2e-4)
    for epoch in range(args.epochs):
        total = 0.
        order = rng.permutation(tr)
        for start in range(0, len(order), args.batch):
            batch = order[start:start+args.batch]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(forward(batch), labels[batch])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(block.parameters(), 1., error_if_nonfinite=True)
            if start == epoch == 0 and norm.item() == 0:
                raise RuntimeError("No gradient reaches stage 6")
            optimizer.step()
            total += loss.item()*len(batch)
        print(f"Fold {f} epoch {epoch+1}/{args.epochs} CE={total/len(tr):.5f}")
    with torch.no_grad():
        pred = torch.cat([forward(va[i:i+args.batch]).softmax(1)
                          for i in range(0, len(va), args.batch)]).cpu()
    tokens.save_atomic(dict(block=block.state_dict(), indices=torch.tensor(va), pred=pred),
                       args.out/f"fold{f}.pt")


def cache_directory(args, protocol):
    if args.reuse_cache_from is None:
        cache = args.out/"cache"
        cache.mkdir(parents=True, exist_ok=True)
        return cache
    source = args.reuse_cache_from.resolve()
    if source == args.out:
        raise ValueError("Use a separate --out for the new training protocol")
    previous = json.loads((source/"protocol.json").read_text())
    for key, value in protocol.items():
        if previous.get(key) != value:
            raise ValueError(f"Different Expanded2 inputs in source cache: {key}")
    protocol["cache_source"] = str(source)
    protocol["cache_code"] = previous["code"]
    return source/"cache"


def run(args):
    _, protocol, ids, classes, folds, y, portal, diff, matrices, _, ref = spatial.inputs(args)
    bundle = args.work/"expanded2"
    meta = json.loads((bundle/"model.json").read_text())
    if meta["classes"] != classes or tuple(meta["phases"]) != PHASES or meta["version"] != 1:
        raise ValueError("Unexpected Expanded2 bundle")
    args.out.mkdir(parents=True, exist_ok=True)
    cache = cache_directory(args, protocol)
    heads = [bundle/f"head_{f}.npz" for f in range(5)]
    digest = hashlib.sha256()
    for path in [Path(__file__), Path(tokens.__file__), Path(expanded2.__file__), *heads]:
        digest.update(path.read_bytes())
    protocol.update(code=digest.hexdigest(), lr=args.lr, seed=args.seed,
                    epochs=args.epochs, batch=args.batch)
    spatial.local.protect(args.out/"protocol.json", protocol)
    jobs, files, controls = [], [], []
    for f, path in enumerate(heads):
        with np.load(path, allow_pickle=False) as head:
            p = expanded2.predict_head(head, portal, diff, matrices)
            np.testing.assert_allclose(p[folds==f], ref[folds==f], atol=1e-5, rtol=1e-5)
            controls.append((p, linear_map(head)))
    print(f"Verified Expanded2 on {len(ids)} patients, 5 folds")
    config = spatial.yaml.safe_load(args.config.read_text())
    manifest = spatial.pd.read_csv(config["data"]["manifest"], dtype={"patient_id": str})
    paths = expanded2.radar.inputs(manifest, config["classifier"]["class_names"])
    for i, pid in enumerate(ids):
        files.append([])
        for phase in PHASES:
            src = Path(paths.loc[pid, phase]).resolve()
            expected = portal[i] if phase == "portal" else (
                portal[i]+diff[i, spatial.rr.fusion.EXTRA.index(phase)])
            dest = cache/f"{i}_{phase}.pt"
            if args.reuse_cache_from is not None and not dest.is_file():
                raise FileNotFoundError(f"Incomplete source cache: {dest}")
            files[-1].append(dest)
            jobs.append((src, dest, expected))
    print(f"Using cache {cache}")
    initial, tail = prepare(args.work, jobs, cache)
    torch.cuda.empty_cache()
    probs = np.full_like(ref, np.nan)
    for f, (p, weights) in enumerate(controls):
        va, tr = np.flatnonzero(folds==f), np.flatnonzero(folds!=f)
        dest = args.out/f"fold{f}.pt"
        if not dest.exists():
            fit(args, f, initial, tail, files, y, tr, va, p, weights)
        saved = torch.load(dest, map_location="cpu", weights_only=True)
        np.testing.assert_array_equal(saved["indices"].numpy(), va)
        probs[va] = saved["pred"].numpy()
        print(f"Fold {f} macro-F1 {spatial.local.f1_score(y[va], probs[va].argmax(1), average='macro'):.4f}")
    spatial.regions.report(args.out, ids, classes, y, ["expanded2", "last_block"],
                           np.stack([ref, probs]), folds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reuse-cache-from", type=Path,
                        help="Previous run directory with a complete stage-5 cache")
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.out = (args.out or args.work/"last_block").resolve()
    if min(args.batch, args.epochs) < 1 or not 0 < args.lr < 1:
        parser.error("Invalid batch, epochs or learning rate")
    run(args)
