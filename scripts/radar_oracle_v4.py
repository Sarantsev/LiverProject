"""Label-aware ceiling for the saved v4 heads and legal sector edits. Never for inference."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import train_radar_rl_v4 as v4
from train_radar_regions import groups

MM = (0, 2, 5, 10)


def configurations(available):
    # Depth 1 is unchanged. Each action edits a distinct sector, in any order.
    options = [[1] + [d for d, ok in zip((0, 2, 3), sector) if ok]
               for sector in available.reshape(3, 8).T]
    depths = np.indices(tuple(map(len, options)), dtype=np.int8).reshape(8, -1).T
    for i, values in enumerate(options):
        depths[:, i] = np.asarray(values)[depths[:, i]]
    return depths[(depths != 1).sum(1) <= v4.BUDGET]


@torch.inference_mode()
def search(row, context, head, fixed, history, agent, device, batch):
    data = v4.v3.pack([row], device)
    selected, available = v4.initial(data)
    avail = available.cpu().numpy()[0]
    depths = configurations(avail)
    replay = np.ones(8, int)
    for step, a in enumerate(history):
        if a == v4.STOP:
            if np.any(history[step:] != v4.STOP):
                raise ValueError("Actions after STOP")
            break
        if not 0 <= a < 24 or not avail[a] or replay[a % 8] != 1:
            raise ValueError("Illegal v4 action")
        replay[a % 8] = (0, 2, 3)[a // 8]
    index, = np.flatnonzero((depths == replay).all(1))
    if not avail.any():
        probs = fixed[None]
    else:
        original = v4.v3.union_stats(data, selected).cpu().numpy()[0]
        np.testing.assert_allclose(original, context, atol=1e-5, rtol=1e-5)
        mean, scale, weight = head
        offset = np.log(fixed) - ((context-mean)/scale).clip(-5, 5) @ weight
        offset, mean, scale, weight = [torch.as_tensor(x, device=device, dtype=torch.float64)
                                       for x in (offset, mean, scale, weight)]
        layers = torch.arange(3, device=device)[None, :, None]
        size = min(batch, max(1, 2_000_000 // data[0].shape[1]))
        chunks = []
        for d in torch.as_tensor(depths, device=device).split(size):
            opened = (layers < d[:, None, :]).flatten(1) & available
            expanded = tuple(t.expand(len(d), *t.shape[1:]) for t in data)
            stats = v4.v3.union_stats(expanded, opened)
            logits = offset + ((stats-mean)/scale).clamp(-5, 5) @ weight
            chunks.append(logits.softmax(1))
        probs = torch.cat(chunks).cpu().numpy()
        probs[0] = fixed  # immediate STOP preserves the saved probabilities exactly
    if not np.isfinite(probs).all():
        raise ValueError("Invalid probabilities")
    np.testing.assert_allclose(probs[index], agent, atol=1e-8, rtol=1e-6)
    pred = probs.argmax(1)
    if pred[index] != agent.argmax():
        raise ValueError("Replay class mismatch")
    edits = (depths != 1).sum(1)
    witnesses = {}
    for c in np.unique(pred):
        idx = np.flatnonzero(pred == c)
        witnesses[str(c)] = depths[idx[edits[idx].argmin()]].tolist()
    return dict(count=len(depths), witnesses=witnesses)


def metrics(y, p, k):
    cm = np.bincount(k*y+p, minlength=k*k).reshape(k, k)
    denom = cm.sum(0)+cm.sum(1)
    return dict(correct=int(np.trace(cm)), accuracy=np.mean(p == y),
                macro_f1=np.mean(2*cm.diagonal()/denom.clip(min=1)))


def optimum(y, reachable):
    # Correcting a mistake never decreases any class F1. With all reachable
    # TPs fixed, macro-F1 is convex in the vector of remaining FP counts.
    # A maximum occurs at a vertex. A generic linear objective exposing that
    # vertex assigns each unavoidable error to its first reachable class in
    # one shared priority order. Only 4! orders need to be checked.
    k = reachable.shape[1]
    correct = reachable[np.arange(len(y)), y]
    def candidate(order):
        order = np.asarray(order)
        return np.where(correct, y, order[reachable[:, order].argmax(1)])
    return max(map(candidate, itertools.permutations(range(k))),
               key=lambda p: metrics(y, p, k)["macro_f1"])


def run(args):
    work = args.work
    src = work/"rl_patches_v4"
    cache = work/"rl_patches_v3/cache"
    out = work/"rl_oracle_v4"
    spec = work/"local_screen/protocol.json"
    reference = src/"expanded2/per_patient.csv"
    features = work/"regions_multi/features.csv"
    protocol = json.loads(spec.read_text())
    classes = np.array(protocol["classes"])
    frame = pd.read_csv(reference)
    np.testing.assert_array_equal(frame.patient_id, protocol["patients"])
    np.testing.assert_array_equal(sorted(frame.fold.unique()), range(5))
    context = pd.read_csv(features, index_col="patient_id").loc[
        frame.patient_id, groups(False)["expanded2"]].to_numpy(float)
    y = np.array([list(classes).index(c) for c in frame.true])
    paths = [src/f"fold{f}.npz" for f in range(5)]
    digest = hashlib.sha256()
    for p in [Path(__file__), Path(v4.__file__), Path(v4.v3.__file__), spec,
              reference, features, src/"protocol.json", *paths]:
        digest.update(p.read_bytes())
    for i in range(len(y)):
        info = (cache/f"{i}.npz").stat()
        digest.update(f"{info.st_size}:{info.st_mtime_ns};".encode())
    out.mkdir(exist_ok=True)
    v4.local.protect(out/"protocol.json", dict(signature=digest.hexdigest(), device=args.device))
    results = [None]*len(y)
    print(f"Exhaustive v4 oracle, {len(y)} patients, {args.device}, no training")
    for f, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as saved:
            test = saved["test"]
            np.testing.assert_array_equal(test, np.flatnonzero(frame.fold == f))
            head = [saved["expanded_"+key][-8:] for key in ("mean", "std", "weight")]
            pred, history = saved["pred"], saved["history"]
        for name, p in zip(v4.NAMES[2:], pred):
            frame.loc[test, name] = classes[p.argmax(1)]
        for j, i in enumerate(test):
            dest = out/f"patient_{i}.json"
            if not dest.exists():
                with np.load(cache/f"{i}.npz", allow_pickle=False) as row:
                    result = search(row, context[i], head, pred[0,j], history[j],
                                    pred[2,j], args.device, args.batch_size)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(result))
                tmp.replace(dest)
            results[i] = json.loads(dest.read_text())
            if j % 10 == 0 or j+1 == len(test):
                print(f"fold {f}: {j+1}/{len(test)}", flush=True)
    reachable = np.array([[str(c) in r["witnesses"] for c in range(len(classes))]
                          for r in results])
    oracle = optimum(y, reachable)
    frame["oracle"] = classes[oracle]
    frame["configurations"] = [r["count"] for r in results]
    frame["reachable"] = ["|".join(classes[a]) for a in reachable]
    frame["oracle_mm"] = [json.dumps([MM[d] for d in r["witnesses"][str(c)]])
                          for r, c in zip(results, oracle)]
    frame = frame.rename(columns={"pred":"expanded2"}).drop(columns=["p_"+c for c in classes])
    frame["recoverable"] = (frame.rl_v4 != frame.true) & (oracle == y)
    frame["unreachable"] = oracle != y
    frame.to_csv(out/"per_patient.csv", index=False)
    rows = []
    for name in ("expanded2", *v4.NAMES[2:], "oracle"):
        p = np.array([list(classes).index(c) for c in frame[name]])
        rows.append(dict(model=name, **metrics(y, p, len(classes)),
                         corrected_vs_v4=int(((p == y) & (frame.rl_v4 != frame.true)).sum()),
                         lost_vs_v4=int(((p != y) & (frame.rl_v4 == frame.true)).sum())))
    summary = pd.DataFrame(rows)
    counts = frame.groupby("true").agg(patients=("true","size"), recoverable=("recoverable","sum"),
                                       unreachable=("unreachable","sum"))
    summary.to_csv(out/"summary.csv", index=False)
    counts.to_csv(out/"by_class.csv")
    print(summary.round(5).to_string(index=False), counts, sep="\n")
    print("Configurations:", frame.configurations.sum(), "Patients with multiple reachable classes:",
          (reachable.sum(1)>1).sum())
    print("Label-aware ceiling only. Done:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    run(args)
