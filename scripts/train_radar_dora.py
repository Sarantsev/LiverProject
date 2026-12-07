"""Four-phase RADAR DoRA x SupCon ablation. See scripts/run_radar_dora.sh."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
import yaml

import radar_probe as radar
from radar_dora_tokens import LiverTail, extract, pad, prepare_token, save_atomic
from liver_sppvr.train.losses import supcon_loss
from liver_sppvr.train.metrics import cls_metrics, SUMMARY_KEYS
from liver_sppvr.train.splits import make_kfold_splits
from train_radar_repeated import bootstrap_f1

MODES = ("frozen", "frozen_supcon", "dora", "dora_supcon")


def cohort(config, work):
    cfg = yaml.safe_load(config.read_text())
    names = cfg["classifier"]["class_names"]
    classes = radar.merged_class_names(names, radar.MERGE)
    man = pd.read_csv(cfg["data"]["manifest"], dtype={"patient_id": str})
    paths = radar.inputs(man, names).sort_index()
    ids = paths.index.to_numpy(str)
    labels = radar.labels_from_manifest(man, names)
    y = np.array([classes.index(radar.MERGE.get(names[labels[p]], names[labels[p]])) for p in ids])
    folds = np.full(len(ids), -1)
    for i, (_, val) in enumerate(make_kfold_splits(labels, k=5, seed=cfg["project"]["seed"])):
        folds[paths.index.get_indexer(val)] = i
    if set(folds) != set(range(5)) or len(classes) != 4:
        raise ValueError("Expected five patient folds and four classes")
    ref = work/"regions_multi/expanded2/per_patient.csv"
    if ref.exists():
        df = pd.read_csv(ref, dtype={"patient_id": str}).set_index("patient_id")
        if (not df.index.is_unique or set(df.index) != set(ids)
                or not np.array_equal(df.loc[ids, "true"], np.array(classes)[y])
                or set(df.fold) != set(range(5))):
            raise ValueError("Invalid patient folds or labels in expanded2")
        folds = df.loc[ids, "fold"].to_numpy(int)
        print("Using expanded2 patient splits")
    if any(len(np.unique(y[folds == f])) != 4 for f in range(5)):
        raise ValueError("Missing diagnosis in validation fold")
    return paths, classes, y, folds


def token_paths(paths, root):
    jobs, files = [], []
    for pid, row in paths.iterrows():
        case = []
        for phase in radar.PHASES:
            src = Path(row[phase]).resolve()
            dest = root/radar.cache_path(root, pid, phase, src).with_suffix(".pt").name
            jobs.append((src, dest))
            case.append(dest)
        files.append(case)
    return jobs, files


class Classifier(nn.Module):
    def __init__(self, tail, mean, std, rank):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std.clamp_min(1e-5))
        size = mean.numel()
        self.shared = nn.Sequential(nn.Linear(size, 128), nn.LayerNorm(128), nn.GELU())
        self.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(128, 4))
        self.project = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64))
        self.tail = tail
        if tail is not None:
            tail.adapt(rank)

    def forward(self, inputs):
        query = self.tail(*inputs).reshape(-1, *self.mean.shape) if self.tail is not None else inputs
        h = self.shared(((query.float()-self.mean)/self.std).flatten(1))
        return self.classifier(h), F.normalize(self.project(h).float(), dim=1)


def batches(train, y, size, seed):
    """Distinct patients and at least two examples per class in each batch."""
    rng = np.random.default_rng(seed)
    by_class = [train[y[train] == c] for c in range(4)]
    k = size//4
    if min(map(len, by_class)) < k:
        raise ValueError("Not enough training patients for this batch size")
    # Cycle through shuffled class pools, avoiding duplicate patients inside a batch.
    pools = [list(rng.permutation(c)) for c in by_class]
    for _ in range((len(train)+size-1)//size):
        batch = []
        for group, pool in zip(by_class, pools):
            if len(pool) < k:
                extra = rng.permutation(np.setdiff1d(group, pool))
                pool[:0] = list(extra)
            batch.extend(pool[-k:])
            del pool[-k:]
        yield rng.permutation(batch)


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def batch_input(files, queries, indices, adapt, device):
    if not adapt:
        return queries[indices].to(device)
    records = [read(path)["scales"] for i in indices for path in files[i]]
    scales, mask = pad(records)
    return [t.to(device, dtype=torch.float32) for t in scales], mask.to(device)


def fit(args, files, queries, y, tr, va, mode, fold, tail_state, folder, device):
    seed = args.seed + fold
    adapt = mode.startswith("dora")
    weight = args.supcon if mode.endswith("supcon") else 0.
    tail = None
    if adapt:
        tail = LiverTail([320, 320, 256])
        tail.load_state_dict(tail_state)
    # Identical classifier initialization even when constructing a tail consumed RNG.
    torch.manual_seed(seed)
    model = Classifier(tail, queries[tr].mean(0), queries[tr].std(0, unbiased=False), args.rank).to(device)
    groups = [dict(params=[p for n, p in model.named_parameters() if not n.startswith("tail.")], lr=args.lr)]
    if adapt:
        groups.append(dict(params=[p for p in tail.parameters() if p.requires_grad], lr=args.adapter_lr))
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    labels = torch.as_tensor(y, device=device, dtype=torch.long)
    checkpoint = folder/"last.pt"
    start = 0
    if checkpoint.exists():
        saved = read(checkpoint)
        model.load_state_dict(saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["epoch"]
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"{mode} fold={fold} start={start} bf16={amp} trainable="
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad)}", flush=True)
    for epoch in range(start, args.epochs):
        torch.manual_seed(seed + 1000*epoch)
        model.train()
        values = []
        for idx in batches(tr, y, args.batch, seed+1000*epoch):
            inputs = batch_input(files, queries, idx, adapt, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
                logits, z = model(inputs)
            target = labels[idx]
            ce = F.cross_entropy(logits.float(), target)
            con = supcon_loss(z, target, temperature=.1) if weight else ce.new_zeros(())
            loss = ce + weight*con
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            values.append([ce.item(), con.item()])
        a, b = np.mean(values, axis=0)
        print(f"{mode} fold={fold} epoch {epoch+1}/{args.epochs} CE={a:.4f} SupCon={b:.4f}", flush=True)
        save_atomic(dict(epoch=epoch+1, state=model.state_dict(), optimizer=optimizer.state_dict()), checkpoint)
    # Fixed epoch count. No outer-fold feedback during training.
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(va), args.batch):
            idx = va[start:start+args.batch]
            inputs = batch_input(files, queries, idx, adapt, device)
            logits, _ = model(inputs)
            probs.append(logits.float().softmax(-1).cpu())
    result = torch.cat(probs)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite predictions")
    save_atomic(dict(indices=torch.tensor(va), probs=result), folder/"oof.pt")
    print(f"{mode} done fold={fold} macro-F1="
          f"{cls_metrics(y[va], result.argmax(1).numpy(), result.numpy(), 4)['macro_f1']:.4f}", flush=True)


def report(out, ids, classes, folds, y):
    summary, per_class, preds, by_fold = [], [], [], []
    labels = np.array(classes)
    for mode in MODES:
        prob = np.full((len(ids), 4), np.nan)
        for f in range(5):
            val = np.flatnonzero(folds == f)
            data = read(out/mode/f"fold{f}"/"oof.pt")
            if not np.array_equal(data["indices"].numpy(), val):
                raise ValueError(f"Invalid OOF indices {mode} fold{f}")
            prob[val] = data["probs"].numpy()
            scores = cls_metrics(y[val], prob[val].argmax(1), prob[val], 4)
            by_fold.append(dict(model=mode, fold=f, **{k: scores[k] for k in SUMMARY_KEYS}))
        if not np.allclose(prob.sum(1), 1) or (prob < 0).any():
            raise ValueError("Invalid OOF probabilities")
        pred = prob.argmax(1)
        preds.append(pred)
        m = cls_metrics(y, pred, prob, 4)
        summary.append(dict(model=mode, **{k: m[k] for k in SUMMARY_KEYS}))
        for i, c in enumerate(classes):
            per_class.append(dict(model=mode, diagnosis=c,
                                  **{k: m["per_"+k][i] for k in ("sens", "spec", "f1", "auc")}))
        pd.DataFrame(m["confusion"], index=classes, columns=classes).to_csv(out/mode/"confusion_total.csv")
        pd.DataFrame(dict(patient_id=ids, fold=folds, true=labels[y], pred=labels[pred],
                          **dict(zip(["p_"+c for c in classes], prob.T)))).to_csv(out/mode/"per_patient.csv", index=False)
    boot = bootstrap_f1(y, np.array(preds), 5000, 0)
    paired = []
    for j, i in ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2)):
        lo, hi = np.quantile(boot[:, j]-boot[:, i], [.025, .975])
        paired.append(dict(model=MODES[j], reference=MODES[i], low=lo, high=hi,
                           delta_f1=summary[j]["macro_f1"]-summary[i]["macro_f1"]))
    for name, rows in (("per_class", per_class), ("fold_metrics", by_fold),
                       ("paired_f1", paired), ("summary", summary)):
        pd.DataFrame(rows).to_csv(out/(name+".csv"), index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    print(pd.DataFrame(paired).round(4).to_string(index=False))


def prepare_queries(files, out, spec):
    out.mkdir(exist_ok=True, parents=True)
    protocol = out/"protocol.json"
    if protocol.exists():
        old = json.loads(protocol.read_text())
        if old != spec:
            # Older prepare wrote the protocol before reading the first token.
            # Only recover a failed, otherwise empty run with identical inputs.
            if (set(out.iterdir()) != {protocol} or dict(old, digest=spec["digest"]) != spec):
                raise ValueError("Protocol changed. Use another --out")
    elif any(out.iterdir()):
        raise ValueError("Use a fresh output directory")
    rows, converted = [], 0
    for i, group in enumerate(files, 1):
        row = []
        for path in group:
            try:
                query, changed = prepare_token(path)
            except Exception as exc:
                raise RuntimeError(f"Cannot prepare RADAR cache {path}: {exc}") from exc
            converted += int(changed)
            row.append(query)
        rows.append(torch.stack(row))
        if i == 1 or i % 25 == 0 or i == len(files):
            print(f"prepare {i}/{len(files)} patients, converted {converted} files", flush=True)
    queries = torch.stack(rows)
    if queries.shape != (len(files), 4, 256) or not torch.isfinite(queries).all():
        raise ValueError("Invalid query cache")
    tmp = protocol.with_suffix(".tmp")
    tmp.write_text(json.dumps(spec, indent=2))
    tmp.replace(protocol)
    save_atomic(queries, out/"queries.pt")


def main(args):
    work = args.work.resolve()
    paths, classes, y, folds = cohort(args.config, work)
    out = (args.out or work/"dora_supcon").resolve()
    root = work/"dora_tokens_v1"
    root.mkdir(exist_ok=True, parents=True)
    jobs, files = token_paths(paths, root)
    print(f"{len(paths)} patients, {len(jobs)} scans, {sum(p.exists() for _, p in jobs)} cached", flush=True)
    if args.stage == "extract":
        return extract(work, jobs, root, args.worker, args.workers)
    tail_state = read(root/"tail.pt")
    code = [Path(__file__), Path(__file__).with_name("radar_dora_tokens.py"),
            Path("liver_sppvr/models/lora.py"), Path("liver_sppvr/train/losses.py")]
    spec = dict(patients=list(paths.index), y=y.tolist(), folds=folds.tolist(), classes=classes,
                phases=list(radar.PHASES), files=[p.name for _, p in jobs], seed=args.seed,
                epochs=args.epochs, batch=args.batch, lr=args.lr, adapter_lr=args.adapter_lr,
                rank=args.rank, supcon=args.supcon, digest=hashlib.sha256(
                    b"".join(p.read_bytes() for p in code+[root/"tail.pt"])).hexdigest())
    if args.stage == "prepare":
        return prepare_queries(files, out, spec)
    if json.loads((out/"protocol.json").read_text()) != spec:
        raise ValueError("Protocol changed. Use another --out")
    if args.stage == "train":
        queries = read(out/"queries.pt")
        for f in range(args.worker, 5, args.workers):
            for mode in MODES:
                folder = out/mode/f"fold{f}"
                folder.mkdir(exist_ok=True, parents=True)
                if not (folder/"oof.pt").exists():
                    fit(args, files, queries, y, np.flatnonzero(folds != f), np.flatnonzero(folds == f),
                        mode, f, tail_state, folder, torch.device("cuda"))
    else:
        report(out, paths.index, classes, folds, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "prepare", "train", "report"])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--adapter-lr", type=float, default=.0001)
    parser.add_argument("--supcon", type=float, default=.2)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers or args.batch < 8 or args.batch % 4 or min(
            args.rank, args.epochs, args.lr, args.adapter_lr, args.supcon) <= 0:
        parser.error("Invalid worker, batch (8,12,...), rank, epochs or learning parameters")
    main(args)
