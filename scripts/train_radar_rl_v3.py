"""Adaptive portal ROI expansion with the same 26-feature head as Expanded2.
Actions 8*layer+octant open the next shell (0-2, 2-5, 5-10 mm).
Octant bits 4,2,1 denote positive R,A,S offsets. Action 24 stops.
"""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from threadpoolctl import threadpool_limits
from torch import nn

import expanded2
import train_radar_spatial as spatial
from train_radar_regions import local, report
from train_radar_rl import STOP, BUDGET, MIN_OPEN, ENTROPY

NAMES = ("expanded2", "core", "random_matched", "rl_v3")


def partition(image, mask):
    ct, lab = nib.load(image), nib.load(mask)
    if len(ct.shape) != 3 or ct.shape != lab.shape or not np.allclose(ct.affine, lab.affine, atol=1e-3, rtol=0):
        raise ValueError(f"Portal/mask mismatch: {mask}")
    raw = np.asarray(lab.dataobj)
    if not ((raw == 0) | (raw == 1)).all():
        raise ValueError(f"Nonbinary mask: {mask}")
    labels, count = ndimage.label(raw, np.ones((3, 3, 3), bool))
    if not count:
        return np.zeros((1, 1, 1)), np.full((1, 1, 1), -1, int)
    main = np.bincount(labels.ravel())[1:].argmax()+1
    box = ndimage.find_objects(labels)[main-1]
    spacing = nib.affines.voxel_sizes(ct.affine)
    pad = np.ceil(10/spacing).astype(int)
    crop = tuple(slice(max(0, s.start-p), min(n, s.stop+p)) for s,p,n in zip(box,pad,ct.shape))
    core = labels[crop] == main
    distance = ndimage.distance_transform_edt(~core, sampling=spacing)
    shell = (raw[crop] == 0) & (distance <= 10+1e-6)
    offsets = np.argwhere(shell) - np.argwhere(core).mean(0)
    octants = (offsets @ ct.affine[:3, :3].T >= 0) @ np.array([4, 2, 1])
    layers = np.searchsorted([2+1e-6, 5+1e-6], distance[shell])
    group = np.full(core.shape, -1, dtype=int)
    group[core] = 0
    group[shell] = 1 + 8*layers + octants
    return np.asarray(ct.dataobj[crop], dtype=np.float32), group


def summarize(image, group):
    """Exact intensity counts and edge sums indexed by BOTH endpoint regions."""
    inside = group >= 0
    values = image[inside].astype(float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite portal HU")
    levels, inverse = np.unique(values, return_inverse=True)
    hist = np.zeros((25, len(levels)), np.int32)
    np.add.at(hist, (group[inside], inverse), 1)
    bins, index = np.unique(np.floor(levels/25), return_inverse=True)
    quantized = np.zeros((25, len(bins)), np.int32)
    np.add.at(quantized, (group[inside], index[inverse]), 1)
    q = np.zeros(group.shape)
    q[inside] = bins[index[inverse]]
    edges = np.zeros((25, 25, 3))
    for axis in (0, 1):
        g, v = np.moveaxis(group, axis, 0), np.moveaxis(q, axis, 0)
        valid = (g[:-1] >= 0) & (g[1:] >= 0)
        pairs = g[:-1][valid]*25 + g[1:][valid]
        d = (v[1:][valid]-v[:-1][valid])**2
        for j, weights in enumerate((None, d, 1/(1+d))):
            edges[:, :, j] += np.bincount(pairs, weights, minlength=625).reshape(25, 25)
    return dict(levels=levels, hist=hist, bins=quantized, edges=edges)


def pack(rows, device):
    def padded(key):
        width = max(row[key].shape[-1] for row in rows)
        x = np.zeros((len(rows), *rows[0][key].shape[:-1], width), dtype=np.float64)
        for i, row in enumerate(rows):
            x[i, ..., :row[key].shape[-1]] = row[key]
        return torch.as_tensor(x, device=device)
    return tuple(padded(key) for key in ("levels", "hist", "bins", "edges"))


def union_stats(data, opened):
    levels, hist, bins, edges = data
    selected = torch.cat([torch.ones_like(opened[:, :1]), opened], 1).double()
    counts = (selected[:, None] @ hist).squeeze(1)
    n = counts.sum(1, keepdim=True).clamp_min(1)
    mean = (counts * levels).sum(1, keepdim=True) / n
    std = ((counts * (levels-mean).square()).sum(1, keepdim=True)/n).sqrt()
    positions = (n-1)*n.new_tensor([.1, .5, .9])
    ranks = torch.cat([positions.floor(), positions.ceil()], 1)
    indices = torch.searchsorted(counts.cumsum(1), ranks, right=True).clamp_max(levels.shape[1]-1)
    lo, hi = levels.gather(1, indices).chunk(2, dim=1)
    percentiles = torch.lerp(lo, hi, positions.frac())
    freq = (selected[:, None] @ bins).squeeze(1)/n
    entropy = -(freq * freq.clamp_min(1e-30).log2()).sum(1, keepdim=True)
    pairs = selected[:, :, None]*selected[:, None, :]
    sums = (pairs.flatten(1)[:, None] @ edges.flatten(1, 2)).squeeze(1)
    return torch.cat([mean, std, percentiles, entropy, sums[:, 1:]/sums[:, :1].clamp_min(1)], 1)


def fit_environment(data, cfg, y, train, target):
    portal, diff, matrices = data
    state = expanded2.fit_head(*data, cfg, y, train)
    def predict(inputs):
        return expanded2.predict_head(state, portal[target], diff[target], inputs)
    core = predict([matrices[0][target]])
    fixed = predict([x[target] for x in matrices])
    # Isolate the variable eight-feature contribution from the fixed logits.
    mean, scale, weights = [state["expanded_"+key][-8:] for key in ("mean", "std", "weight")]
    z = ((matrices[1][target, -8:]-mean)/scale).clip(-5, 5)
    offset = np.log(fixed) - np.nan_to_num(z) @ weights
    return (np.log(core), offset, np.broadcast_to(mean, z.shape), np.broadcast_to(scale, z.shape),
            np.broadcast_to(weights, (len(target), 8, 4))), fixed


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, STOP+1)
        self.value = nn.Linear(64, 1)

    def forward(self, base, scores, stats, opened, available):
        state = torch.cat([base.softmax(1), scores.softmax(1), stats, opened, available], 1)
        h = self.encoder(state.float())
        return self.actor(h), self.value(h).squeeze(1)


def episode(net, data, env, labels=None, random_counts=None):
    base, offset, mean, scale, weights = env
    available = data[1][:, 1:].sum(2) > 0
    opened = torch.zeros_like(available)
    active = available.any(1)
    scores = base
    stats = ((union_stats(data, opened)-mean)/scale).clamp(-5, 5)
    steps, history = [], []
    for step in range(BUDGET):
        remaining = (available & ~opened).reshape(-1, 3, 8)
        frontier = (remaining & (remaining.int().cumsum(1) == 1)).flatten(1)
        if random_counts is not None:
            choice = torch.rand_like(frontier.float()).masked_fill(~frontier, -1).argmax(1)
            action = torch.where(step < random_counts, choice, STOP)
        else:
            logits, value = net(base, scores, stats, opened, available)
            can_stop = ~active | (opened.sum(1) >= MIN_OPEN)
            allowed = torch.cat([frontier & active[:, None], can_stop[:, None]], 1)
            dist = torch.distributions.Categorical(logits=logits.masked_fill(~allowed, -1e9))
            action = dist.sample() if labels is not None else dist.logits.argmax(1)
        history.append(action)
        taken = action != STOP
        opened = opened | (torch.arange(STOP, device=base.device) == action[:, None])
        stats = ((union_stats(data, opened)-mean)/scale).clamp(-5, 5)
        correction = (stats[:, None] @ weights).squeeze(1)
        updated = torch.where(taken[:, None], offset+correction, scores)
        if labels is not None:
            gain = (updated.log_softmax(1)-scores.log_softmax(1)).gather(1, labels[:, None])
            steps.append((active, gain.squeeze(1).float(), value, dist.log_prob(action), dist.entropy()))
        scores = updated
        active = taken & (available & ~opened).any(1)
    if labels is None:
        return scores.softmax(1), torch.stack(history, dim=1)
    returns = torch.zeros_like(value)
    loss = 0
    for active, gain, value, logp, entropy in reversed(steps):
        returns = returns + gain
        advantage = returns - value
        loss = loss + (active * (-logp*advantage.detach()+0.5*advantage.square()-ENTROPY*entropy)).mean()
    return loss


def fit_fold(data, cfg, y, rows, train, test, ref, args, fold):
    torch.manual_seed(args.seed+fold)
    def tensors(arrays):
        return tuple(torch.tensor(a, dtype=torch.float64, device=args.device) for a in arrays)
    inner = []
    indices = []
    for a, b in spatial.StratifiedKFold(5).split(train, y[train]):
        part, _ = fit_environment(data, cfg, y, train[a], train[b])
        inner.append(part)
        indices.extend(train[b])
    env = tensors([np.concatenate(v) for v in zip(*inner)])
    labels = torch.tensor(y[indices], dtype=torch.long, device=args.device)
    patches = pack([rows[i] for i in indices], args.device)
    net = Policy().to(args.device)
    optim = torch.optim.Adam(net.parameters(), lr=.002)
    for epoch in range(args.epochs):
        optim.zero_grad()
        loss = episode(net, patches, env, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        if (epoch+1) % 25 == 0:
            print(f"fold {fold} epoch {epoch+1} loss {loss.item():.5f}", flush=True)
    del patches
    outer, fixed = fit_environment(data, cfg, y, train, test)
    np.testing.assert_allclose(fixed, ref[test], atol=1e-5)
    patches = pack([rows[i] for i in test], args.device)
    env = tensors(outer)
    with torch.no_grad():
        prob, actions = episode(net.eval(), patches, env)
        count = (actions != STOP).sum(1)
        random, _ = episode(net, patches, env, random_counts=count)
    state = {k: v.cpu().numpy() for k, v in net.state_dict().items()}
    pred = np.stack([ref[test], np.exp(outer[0]), random.cpu().numpy(), prob.cpu().numpy()])
    return pred, actions.cpu().numpy(), state


def run(args):
    tasks, spec, ids, classes, folds, y, portal, diff, matrices, settings, ref = spatial.inputs(args)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    for path in (__file__, expanded2.__file__, spatial.__file__):
        digest.update(Path(path).read_bytes())
    spec.update(code=digest.hexdigest(), seed=args.seed, epochs=args.epochs, device=args.device,
                entropy=ENTROPY, min_open=MIN_OPEN, budget=BUDGET)
    local.protect(out/"protocol.json", spec)
    cache = out/"cache"
    cache.mkdir(exist_ok=True)
    rows = []
    print(f"RL v3: {len(ids)} patients, {args.device}, fixed OOF masks", flush=True)
    for i, (image, mask, _) in enumerate(tasks):
        path = cache/f"{i}.npz"
        if not path.exists():
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **summarize(*partition(image, mask)))
            temp.replace(path)
        with np.load(path, allow_pickle=False) as saved:
            rows.append(dict(saved))
        if (i+1) % 25 == 0:
            print(f"cached {i+1}/{len(ids)}", flush=True)
    counts = np.array([(r["hist"][1:].sum(1)>0).sum() for r in rows])
    nonempty = np.array([len(r["levels"]) > 0 for r in rows])
    np.testing.assert_array_equal(nonempty, np.isfinite(matrices[1]).all(1))
    # Reconstruct the entire first shell independently of the training code.
    valid = np.flatnonzero(nonempty)
    for start in range(0, len(valid), 32):
        idx = valid[start:start+32]
        packed = pack([rows[i] for i in idx], args.device)
        first = torch.zeros((len(idx), STOP), device=args.device, dtype=torch.bool)
        first[:, :8] = True
        np.testing.assert_allclose(union_stats(packed, first).cpu().numpy(),
                                   matrices[1][idx, -8:], atol=1e-5, rtol=1e-5)
    print(f"Expanded2 ROI verified: {len(valid)}, empty: {(~nonempty).sum()}", flush=True)
    probs = np.empty((len(NAMES), len(ids), 4))
    actions = np.full((len(ids), BUDGET), STOP)
    for f in range(5):
        train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        path = out/f"fold{f}.npz"
        if not path.exists():
            pred, history, state = fit_fold((portal, diff, matrices), settings[f], y, rows,
                                             train, test, ref, args, f)
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, pred=pred, history=history, test=test, **state)
            temp.replace(path)
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["test"], test)
            probs[:, test] = saved["pred"]
            actions[test] = saved["history"]
        print(f"[{f+1}/5] Macro-F1", {name: round(local.f1_score(y[test], p[test].argmax(1),
              average="macro"), 4) for name, p in zip(NAMES, probs)}, flush=True)
    opened = (actions != STOP).sum(1)
    if np.any(opened < np.minimum(counts, MIN_OPEN)):
        raise RuntimeError("Invalid early stop")
    pd.DataFrame(dict(patient_id=ids, fold=folds, available=counts, opened=opened,
                      actions=[json.dumps(row[row != STOP].tolist()) for row in actions])).to_csv(
                          out/"actions.csv", index=False)
    print(f"Mean opened {opened.mean():.2f}, immediate stops {(opened==0).sum()}")
    report(out, ids, classes, y, NAMES, probs, folds)
    control = out/"vs_random"
    control.mkdir(exist_ok=True)
    report(control, ids, classes, y, NAMES[2:], probs[2:], folds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable, use --device cpu")
    if args.epochs < 1:
        parser.error("Expected positive epochs")
    args.work = args.work.resolve()
    args.out = args.out or args.work/"rl_patches_v3"
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
