"""Fresh classifier + actor-critic on variable ROIs, using the completed v3 cache read-only.
Each sector starts at 2 mm. Actions 0..7 shrink to core, 8..15 extend to
5 mm, 16..23 extend to 10 mm. Each sector can change once. 24 stops.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

import train_radar_rl_v3 as v3
from train_radar_rl_v3 import BUDGET, STOP, ENTROPY, expanded2, local, spatial, report

NAMES = ("expanded2", "rl_v3", "augmented_2mm", "random_matched", "rl_v4")


def initial(data):
    available = data[1][:, 1:].sum(2) > 0
    selected = available.clone()
    selected[:, 8:] = False
    return selected, available


def choices(available, used):
    return available & ~used.repeat(1, 3)


def edit(selected, available, used, action):
    sector = (action[:, None] % 8 == torch.arange(8, device=action.device)) & (action[:, None] != STOP)
    layers = torch.arange(3, device=action.device).repeat_interleave(8)
    depth = torch.where(action < 8, 0, action // 8 + 1)
    mask = torch.where(sector.repeat(1, 3), layers < depth[:, None], selected)
    return mask & available, used | sector


def random_action(allowed):
    pick = torch.rand_like(allowed.float()).masked_fill(~allowed, -1).argmax(1)
    return torch.where(allowed.any(1), pick, STOP)


def augment(rows, fixed, device):
    """Equal contribution per patient. Include baseline and prefixes of two random paths."""
    batches = []
    for start in range(0, len(rows), 32):
        data = v3.pack(rows[start:start+32], device)
        first, available = initial(data)
        features = [v3.union_stats(data, first)]
        for _ in range(2):
            selected = first
            used = torch.zeros_like(first[:, :8])
            for step in range(BUDGET):
                action = random_action(choices(available, used))
                selected, used = edit(selected, available, used, action)
                features.append(v3.union_stats(data, selected))
        batches.append(torch.stack(features, 1).cpu().numpy())
    result = np.concatenate(batches)
    valid = np.isfinite(fixed).all(1)
    np.testing.assert_allclose(result[valid, 0], fixed[valid, -8:], atol=1e-5, rtol=1e-5)
    result[~valid] = np.nan
    return result


def environment(data, cfg, y, variants, train, target, save=None):
    portal, diff, matrices = data
    # Fit portal, phase and core heads on this partition from scratch.
    head = expanded2.fit_head(portal, diff, matrices[:1], cfg, y, train)
    valid = train[np.isfinite(matrices[1][train]).all(1)]
    copies = variants.shape[1]
    lesion = np.repeat(matrices[0][valid], copies, axis=0)
    design = np.column_stack([lesion, variants[valid].reshape(-1, 8)])
    scaler = local.StandardScaler().fit(design)
    base = expanded2.predict_head(head, portal[valid], diff[valid], [])
    weight = local.rr.residual(scaler.transform(design).clip(-5, 5),
                               np.repeat(np.log(base), copies, 0), np.repeat(y[valid], copies),
                               (cfg["expanded_l2"],))
    head.update(expanded_mean=scaler.mean_, expanded_std=scaler.scale_, expanded_weight=weight)
    if save is not None:
        save.update(head)
    fixed = expanded2.predict_head(head, portal[target], diff[target], [m[target] for m in matrices])
    mean, scale = scaler.mean_[-8:], scaler.scale_[-8:]
    z = ((matrices[1][target, -8:] - mean)/scale).clip(-5, 5)
    offset = np.log(fixed) - np.nan_to_num(z) @ weight[-8:]
    return (np.log(fixed), offset, np.broadcast_to(mean, z.shape), np.broadcast_to(scale, z.shape),
            np.broadcast_to(weight[-8:], (len(target), 8, 4)))


def episode(net, data, env, labels=None, budget=None):
    base, offset, mean, scale, weight = env
    selected, available = initial(data)
    used = torch.zeros_like(selected[:, :8])
    active = available.any(1)
    scores = base
    z = ((v3.union_stats(data, selected)-mean)/scale).clip(-5, 5)
    history, steps = [], []
    for step in range(BUDGET):
        allowed = choices(available, used) & active[:, None]
        if budget is None:
            logits, value = net(base, scores, z, selected, allowed)
            legal = torch.cat([allowed, torch.ones_like(active[:, None])], 1)
            dist = torch.distributions.Categorical(logits=logits.masked_fill(~legal, -1e9))
            action = dist.sample() if labels is not None else dist.logits.argmax(1)
        else:
            action = torch.where(step < budget, random_action(allowed), STOP)
        history.append(action)
        selected, used = edit(selected, available, used, action)
        z = ((v3.union_stats(data, selected)-mean)/scale).clip(-5, 5)
        changed = action != STOP
        updated = torch.where(changed[:, None], offset + (z[:, None] @ weight).squeeze(1), scores)
        if labels is not None:
            gain = (updated.log_softmax(1)-scores.log_softmax(1)).gather(1, labels[:, None])
            steps.append((active, gain.squeeze(1).float(), value, dist.log_prob(action), dist.entropy()))
        scores = updated
        active = changed & choices(available, used).any(1)
    if labels is None:
        return scores.softmax(1), torch.stack(history, 1)
    # Undiscounted gains telescope to log P(final) - log P(initial 2 mm).
    returns = torch.zeros_like(value)
    loss = 0
    for active, gain, value, logp, entropy in reversed(steps):
        returns = returns + gain
        advantage = returns - value
        loss = loss + (active * (-logp*advantage.detach()+0.5*advantage.square()-ENTROPY*entropy)).mean()
    return loss


def fit_fold(data, cfg, y, variants, rows, train, test, args, fold):
    torch.manual_seed(args.seed+fold)
    def tensors(arrays):
        return tuple(torch.tensor(a, dtype=torch.float64, device=args.device) for a in arrays)
    inner, indices = [], []
    for a, b in spatial.StratifiedKFold(5).split(train, y[train]):
        inner.append(environment(data, cfg, y, variants, train[a], train[b]))
        indices.extend(train[b])
    env = tensors([np.concatenate(v) for v in zip(*inner)])
    labels = torch.tensor(y[indices], dtype=torch.long, device=args.device)
    patches = v3.pack([rows[i] for i in indices], args.device)
    net = v3.Policy().to(args.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=.002)
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        loss = episode(net, patches, env, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if (epoch+1) % 25 == 0:
            print(f"fold {fold} epoch {epoch+1} loss {loss.item():.5f}", flush=True)
    del patches
    state = {"policy_"+k: v.cpu().numpy() for k, v in net.state_dict().items()}
    outer = environment(data, cfg, y, variants, train, test, state)
    env = tensors(outer)
    patches = v3.pack([rows[i] for i in test], args.device)
    with torch.no_grad():
        prob, actions = episode(net.eval(), patches, env)
        count = (actions != STOP).sum(1)
        control, controls = episode(net, patches, env, budget=count)
        torch.testing.assert_close((controls != STOP).sum(1), count)
    return np.stack([np.exp(outer[0]), control.cpu().numpy(), prob.cpu().numpy()]), actions.cpu().numpy(), state


def run(args):
    tasks, spec, ids, classes, folds, y, portal, diff, matrices, settings, ref = spatial.inputs(args)
    src = args.work/"rl_patches_v3"
    out = args.out
    if out.resolve() == src.resolve():
        raise ValueError("Use a separate output directory")
    previous = json.loads((src/"protocol.json").read_text())
    if any(previous.get(k) != v for k, v in spec.items()):
        raise ValueError("Inputs differ from the previous v3 run")
    out.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    for path in (__file__, v3.__file__, spatial.__file__, expanded2.__file__, src/"protocol.json"):
        digest.update(Path(path).read_bytes())
    local.protect(out/"protocol.json", dict(code=digest.hexdigest(), seed=args.seed,
                                            epochs=args.epochs, device=args.device))
    rows = []
    for i in range(len(tasks)):
        with np.load(src/"cache"/f"{i}.npz", allow_pickle=False) as saved:
            rows.append(dict(saved))
    print(f"RL v4: {len(ids)} patients, {args.device}, fresh heads and policies", flush=True)
    torch.manual_seed(args.seed)
    variants = augment(rows, matrices[1], args.device)
    print(f"Verified 2 mm features. Training ROIs per patient: {variants.shape[1]}", flush=True)
    probs = np.empty((len(NAMES), len(ids), 4))
    history = np.full((len(ids), BUDGET), STOP)
    for f in range(5):
        train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        with np.load(src/f"fold{f}.npz", allow_pickle=False) as old:
            np.testing.assert_array_equal(old["test"], test)
            np.testing.assert_allclose(old["pred"][0], ref[test])
            probs[0, test] = ref[test]
            probs[1, test] = old["pred"][v3.NAMES.index("rl_v3")]
        path = out/f"fold{f}.npz"
        if not path.exists():
            p, actions, state = fit_fold((portal, diff, matrices), settings[f], y, variants,
                                          rows, train, test, args, f)
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, pred=p, history=actions, test=test, **state)
            temp.replace(path)
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["test"], test)
            probs[2:, test] = saved["pred"]
            history[test] = saved["history"]
        print(f"[{f+1}/5] Macro-F1", {name: round(local.f1_score(y[test], p[test].argmax(1),
              average="macro"), 4) for name, p in zip(NAMES, probs)}, flush=True)
    edits = (history != STOP).sum(1)
    print(f"Mean edits {edits.mean():.2f}, unchanged {(edits==0).sum()}")
    pd.DataFrame(dict(patient_id=ids, fold=folds, edits=edits,
                      actions=[json.dumps(row[row != STOP].tolist()) for row in history])).to_csv(
                          out/"actions.csv", index=False)
    report(out, ids, classes, y, NAMES, probs, folds)
    for index, folder in [(2, "vs_fixed"), (3, "vs_random")]:
        pair = out/folder
        pair.mkdir(exist_ok=True)
        report(pair, ids, classes, y, [NAMES[index], NAMES[-1]], probs[[index, -1]], folds)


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
    args.out = args.out or args.work/"rl_patches_v4"
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
