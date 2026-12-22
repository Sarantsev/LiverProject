"""Exploratory portal patch selection on the fixed Expanded2 patient folds.

Actions 0..23 encode 8 octants per shell (0-2, 2-5, 5-10 mm).
Octant bits 4,2,1 indicate positive R,A,S offsets from the main lesion centroid.
Action 24 stops after the minimum number of openings or exhaustion. Only features of opened patches enter the state.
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
from torch import nn
from threadpoolctl import threadpool_limits

import train_radar_spatial as spatial
from train_radar_regions import local, rr, report

STOP = 24
BUDGET = 8
FEATURES = 6
NAMES = ("expanded2", "core", "random_matched", "rl", "random_8")
MIN_OPEN = 2
ENTROPY = 0.005


def patches(image, mask):
    ct, lab = nib.load(image), nib.load(mask)
    if ct.shape != lab.shape or len(ct.shape) != 3 or not np.allclose(ct.affine, lab.affine, atol=1e-3, rtol=0):
        raise ValueError(f"Portal/mask mismatch: {mask}")
    raw = np.asarray(lab.dataobj)
    if not ((raw == 0) | (raw == 1)).all():
        raise ValueError(f"Non-binary mask: {mask}")
    out = np.full((STOP, FEATURES), np.nan)
    if not raw.any():
        return out
    spacing = nib.affines.voxel_sizes(ct.affine)
    labels, _ = ndimage.label(raw, structure=np.ones((3,)*3, bool))
    main = np.bincount(labels.ravel())[1:].argmax() + 1
    box = ndimage.find_objects(labels)[main-1]
    pad = np.ceil(10 / spacing).astype(int)
    crop = tuple(slice(max(0, s.start-p), min(n, s.stop+p))
                 for s, p, n in zip(box, pad, ct.shape))
    core = labels[crop] == main
    dist = ndimage.distance_transform_edt(~core, sampling=spacing)
    select = (raw[crop] == 0) & (dist <= 10 + 1e-6)
    offsets = np.argwhere(select) - np.argwhere(core).mean(axis=0)
    ras = offsets @ ct.affine[:3, :3].T
    octant = (ras >= 0) @ np.array([4, 2, 1])
    shell = np.searchsorted([2 + 1e-6, 5 + 1e-6], dist[select])
    values = np.asarray(ct.dataobj[crop], dtype=float)
    center = np.median(values[core])
    surrounding = values[select]
    if not np.isfinite(surrounding).all() or not np.isfinite(center):
        raise ValueError(f"Nonfinite HU: {image}")
    for action in range(STOP):
        v = surrounding[8*shell + octant == action]
        if len(v) >= 16:
            low, median, high = np.percentile(v, [10, 50, 90])
            out[action] = [v.mean(), v.std(), low, median, high, median-center]
    return out


def environment(portal, diff, matrices, cfg, y, x, train, test, state=None):
    """Fit a shared linear patch correction. Every patient contributes once per random subset."""
    _, base = spatial.base_logits(portal, diff, matrices[:1], cfg, y, train)
    available = np.isfinite(x).all(2)
    values = x[train][available[train]]
    if not len(values):
        raise ValueError("No valid patches in training fold")
    scaler = local.StandardScaler().fit(values)
    z = np.zeros_like(x)
    z[available] = scaler.transform(x[available]).clip(-5, 5)
    # Fit on random prefixes so the classifier sees varying patch counts.
    rng = np.random.default_rng(42)
    valid = train[available[train].any(1)]
    priority = rng.random((len(valid), STOP))
    order = np.argsort(np.where(available[valid], priority, np.inf), axis=1)[:, :BUDGET]
    selected = z[valid[:, None], order]
    counts = np.minimum(available[valid].sum(1), BUDGET)
    keep = np.arange(BUDGET) < counts[:, None]
    prefixes = selected.cumsum(1) / np.arange(1, BUDGET+1)[None, :, None]
    patients = np.broadcast_to(valid[:, None], keep.shape)[keep]
    weights = rr.residual(prefixes[keep], base[patients], y[patients], (0.1,))
    if state is not None:
        state.update(patch_mean=scaler.mean_, patch_scale=scaler.scale_, patch_weights=weights)
    return base[test], z[test], z[test] @ weights, available[test]


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(STOP*(FEATURES+2)+8, 64), nn.Tanh())
        self.actor = nn.Linear(64, STOP+1)
        self.critic = nn.Linear(64, 1)

    def forward(self, base, scores, features, opened, available):
        revealed = features * opened.unsqueeze(-1)
        state = torch.cat([base.softmax(1), scores.softmax(1), opened.float(),
                           available.float(), revealed.flatten(1)], dim=1)
        h = self.encoder(state)
        return self.actor(h), self.critic(h).squeeze(1)


def rollout(net, env, labels=None):
    base, features, delta, available = env
    opened = torch.zeros_like(available)
    active = available.any(1)
    scores = base
    history, steps = [], []
    for _ in range(BUDGET):
        logits, value = net(base, scores, features, opened, available)
        can_stop = ~active | (opened.sum(1) >= MIN_OPEN)
        allowed = torch.cat([available & ~opened & active[:, None], can_stop[:, None]], dim=1)
        dist = torch.distributions.Categorical(logits=logits.masked_fill(~allowed, -1e9))
        action = dist.sample() if labels is not None else dist.logits.argmax(1)
        history.append(action)
        taken = action != STOP
        opened = opened | (torch.arange(STOP, device=base.device) == action[:, None])
        count = opened.sum(1, keepdim=True).clamp_min(1)
        updated = base + (delta * opened.unsqueeze(-1)).sum(1) / count
        if labels is not None:
            gain = (updated.log_softmax(1) - scores.log_softmax(1)).gather(1, labels[:, None])
            reward = gain.squeeze(1)
            steps.append((active, reward, value, dist.log_prob(action), dist.entropy()))
        scores = updated
        active = taken & (available & ~opened).any(1)
    if labels is None:
        return scores.softmax(1), torch.stack(history, dim=1)
    returns = torch.zeros_like(value)
    loss = 0
    for active, reward, value, logp, entropy in reversed(steps):
        returns = reward + returns
        advantage = returns - value
        loss = loss + (active * (-logp*advantage.detach() + 0.5*advantage.square()
                                 - ENTROPY*entropy)).mean()
    return loss


def random_control(env, count, seed):
    base, _, delta, available = env
    rng = np.random.default_rng(seed)
    order = np.argsort(np.where(available, rng.random(available.shape), np.inf), axis=1)
    chosen = np.arange(STOP) < count[:, None]
    correction = (delta[np.arange(len(count))[:, None], order] * chosen[:, :, None]).sum(1)
    return local.softmax(base + correction / np.maximum(1, count[:, None]), axis=1)


def fit_fold(data, cfg, y, x, train, test, reference, args, fold):
    torch.manual_seed(args.seed + fold)
    parts = []
    indices = []
    for a, b in spatial.StratifiedKFold(5).split(train, y[train]):
        parts.append(environment(*data, cfg, y, x, train[a], train[b]))
        indices.extend(train[b])
    def tensors(env):
        return tuple(torch.as_tensor(v, device=args.device,
                                     dtype=torch.bool if v.dtype == bool else torch.float32) for v in env)
    inner = tensors([np.concatenate(block) for block in zip(*parts)])
    labels = torch.as_tensor(y[indices], device=args.device, dtype=torch.long)
    net = ActorCritic().to(args.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.002)
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        loss = rollout(net, inner, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if (epoch+1) % 50 == 0:
            print(f"fold {fold} epoch {epoch+1} loss {loss.item():.5f}", flush=True)
    state = {"policy_"+name: tensor.detach().cpu().numpy() for name, tensor in net.state_dict().items()}
    outer = environment(*data, cfg, y, x, train, test, state)
    _, expanded = spatial.base_logits(*data, cfg, y, train)
    np.testing.assert_allclose(local.softmax(expanded[test], axis=1), reference[test], atol=1e-5)
    with torch.no_grad():
        prob, actions = rollout(net.eval(), tensors(outer))
    history = actions.cpu().numpy()
    count = (history != STOP).sum(1)
    available = outer[3].sum(1)
    if np.any(count < np.minimum(available, MIN_OPEN)):
        raise RuntimeError("Early STOP before minimum budget")
    control = random_control(outer, count, args.seed + fold)
    fixed = random_control(outer, np.minimum(available, BUDGET), args.seed + fold)
    print(f"fold {fold}: opened {count.mean():.2f}, immediate stops {(count==0).sum()}, "
          f"no patches {(available==0).sum()}", flush=True)
    core = local.softmax(outer[0], axis=1)
    policy = prob.cpu().numpy().astype(float)
    stopped = history[:, 0] == STOP
    policy[stopped] = core[stopped]
    return np.stack([reference[test], core, control, policy, fixed]), history, state


def run(args):
    tasks, spec, ids, classes, folds, y, portal, diff, matrices, settings, ref = spatial.inputs(args)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    spec.update(spatial=hashlib.sha256(Path(spatial.__file__).read_bytes()).hexdigest(),
                seed=args.seed, epochs=args.epochs, device=args.device,
                rl=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    local.protect(out/"protocol.json", spec)
    cache = out/"cache"
    cache.mkdir(exist_ok=True)
    print(f"Expanded2 vs RL: {len(ids)} patients, {args.device}, fixed OOF masks", flush=True)
    features = []
    for i, (image, mask, _) in enumerate(tasks):
        path = cache/f"{i}.npy"
        if not path.exists():
            temp = path.with_suffix(".tmp.npy")
            np.save(temp, patches(image, mask))
            temp.replace(path)
        features.append(np.load(path, allow_pickle=False))
        if (i+1) % 25 == 0:
            print(f"patches {i+1}/{len(ids)}", flush=True)
    x = np.stack(features)
    counts = np.isfinite(x).all(2).sum(1)
    print(f"no patches: {(counts==0).sum()}, median available: {np.median(counts)}", flush=True)
    probs = np.empty((len(NAMES), len(ids), 4))
    actions = np.full((len(ids), BUDGET), STOP)
    for f in range(5):
        train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        path = out/f"fold{f}.npz"
        if not path.exists():
            pred, history, state = fit_fold((portal, diff, matrices), settings[f], y, x, train, test, ref, args, f)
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
    pd.DataFrame(dict(patient_id=ids, fold=folds, available=counts, opened=opened,
                      actions=[json.dumps(row[row != STOP].tolist()) for row in actions])).to_csv(
                          out/"actions.csv", index=False)
    print(f"Mean opened {opened.mean():.2f}, immediate stops {(opened==0).sum()}")
    report(out, ids, classes, y, NAMES, probs, folds)
    control = out/"vs_random"
    control.mkdir(exist_ok=True)
    report(control, ids, classes, y, NAMES[2:4], probs[2:4], folds)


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
    args.out = args.out or args.work/"rl_patches_v2"
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
