"""Exploratory RADAR size probes and fold-local representation interventions.

Input coordinates are portal and three phase differences, before Expanded2 PCA.
Target is log1p(total predicted tumour volume in ml). Empty masks are excluded
from size fitting/scoring only. Keep all patients for four-class evaluation.
The radiomics branch retains its original inputs, including volume.
"""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import train_radar_spatial as spatial
from scipy.special import softmax
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, r2_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F
from train_radar_spatial import local, regions, rr

ALPHA = 100.0
SOFT = {"soft_25": 0.25, "soft_50": 0.5, "soft_75": 0.75}
METHODS = (
    "expanded2",
    "linear_projection",
    "leace",
    "residualized",
    *SOFT,
    "adapter_control",
    "adversarial",
    "conditional",
)


def erase(x, t, labels, valid):
    """x is train-standardized. Return transformed matrices for all patients."""
    mean = x[valid].mean(0)
    a = x[valid] - mean
    z = x - mean
    u = t[valid] - t[valid].mean()
    if u @ u < 1e-12:
        raise ValueError("Training volumes have no variation")
    w = Ridge(alpha=ALPHA, fit_intercept=False).fit(a, u).coef_
    direction = np.outer(z @ w, w) / max(w @ w, 1e-20)
    yield "linear_projection", x - direction
    # Scalar LEACE: oblique projection along Cov(X,t) using the unregularized
    # least-squares readout. Use the minimum-norm solution for singular X.
    v = np.linalg.lstsq(a, u, rcond=None)[0]
    fitted = a @ v
    denom = fitted @ fitted
    correction = np.outer(z @ v, u @ a) / denom if denom > 1e-12 else np.zeros_like(x)
    yield "leace", x - correction
    # Only this intervention uses the predicted volume at inference.
    residual = x.copy()
    ok = np.isfinite(t)
    residual[ok] -= np.outer(t[ok] - t[valid].mean(), u @ a / (u @ u))
    yield "residualized", residual
    for name, strength in SOFT.items():
        yield name, x - strength * direction
    # Remove the span of within-class size covariances. Same map for every
    # validation patient, without needing the patient's diagnosis.
    cov = []
    for c in np.unique(labels[valid]):
        ix = valid[labels[valid] == c]
        if len(ix) > 1:
            cov.append((t[ix] - t[ix].mean()) @ (x[ix] - x[ix].mean(0)))
    if not cov:
        raise ValueError("Too few labelled training patients")
    _, s, vt = np.linalg.svd(cov, full_matrices=False)
    basis = vt[s > max(1e-10, s[0] * 1e-10)]
    yield "conditional", x - (z @ basis.T) @ basis


def adapter(x, t, y, tr, seed, epochs, weight):
    """Full-batch residual adapter. Alternate size regression and encoder steps."""
    torch.manual_seed(seed)
    d = x.shape[1]
    encoder = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, d))
    classifier = nn.Linear(d, 4)
    critic = nn.Linear(d, 1)
    opt = torch.optim.AdamW([*encoder.parameters(), *classifier.parameters()], lr=0.001)
    adv = torch.optim.AdamW(critic.parameters(), lr=0.002)
    values = torch.tensor(x, dtype=torch.float32)
    data = values[tr]
    labels = torch.tensor(y[tr], dtype=torch.long)
    mask = np.isfinite(t[tr])
    target = t[tr][mask]
    target = torch.tensor((target - target.mean()) / target.std(), dtype=torch.float32)
    for _ in range(epochs):
        delta = encoder(data)
        h = data + delta
        for _ in range(3):
            adv.zero_grad()
            F.mse_loss(critic(h.detach()[mask]).flatten(), target).backward()
            adv.step()
        opt.zero_grad()
        loss = F.cross_entropy(classifier(h), labels) + 0.1 * delta.square().mean()
        # Bounded size term prevents unbounded growth of adversarial errors.
        loss -= weight * torch.log1p(F.mse_loss(critic(h[mask]).flatten(), target))
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        return (values + encoder(values)).numpy().astype(float)


def probe(x, t, valid, va):
    scaler = StandardScaler().fit(x[valid])
    model = Ridge(alpha=ALPHA).fit(scaler.transform(x[valid]), t[valid])
    return model.predict(scaler.transform(x[va]))


def fold(portal, diff, matrices, cfg, y, tr, va, seed, epochs, weight):
    t = matrices[0][:, 0]
    valid = tr[np.isfinite(t[tr])]
    if len(valid) < 2 or np.std(t[valid]) < 1e-8:
        raise ValueError("Need variable, nonempty training volumes")
    x = np.column_stack((portal, diff.reshape(len(y), -1)))
    scaler = StandardScaler().fit(x[tr])
    z = scaler.transform(x)
    raw = np.column_stack((portal, (portal[:, None, :] + diff).reshape(len(y), -1)))
    probes = {
        "portal": probe(portal, t, valid, va),
        "all_phases": probe(raw, t, valid, va),
        "expanded2_input": probe(x, t, valid, va),
    }
    for i, name in enumerate(rr.fusion.EXTRA):
        probes[name] = probe(portal + diff[:, i], t, valid, va)
    scores = {}

    def evaluate(name, features):
        if name != "expanded2":
            probes[name] = probe(features, t, valid, va)
        data = x if name == "expanded2" else scaler.inverse_transform(features)
        p = data[:, : portal.shape[1]]
        differences = data[:, portal.shape[1] :].reshape(diff.shape)
        _, logits = spatial.base_logits(p, differences, matrices, cfg, y, tr)
        scores[name] = softmax(logits[va], axis=1)

    evaluate("expanded2", z)
    for name, features in erase(z, t, y, valid):
        evaluate(name, features)
    for name, w in (("adapter_control", 0.0), ("adversarial", weight)):
        evaluate(name, adapter(z, t, y, tr, seed, epochs, w))
    return np.stack([scores[k] for k in METHODS]), probes


def report_probes(out, ids, folds, t, estimates):
    good = np.isfinite(t)
    table = pd.DataFrame(dict(patient_id=ids, fold=folds, log1p_ml=t, **estimates))
    table.loc[good].to_csv(out / "probe_oof.csv", index=False)
    rows = []
    for name, v in estimates.items():
        for f in [-1, *range(5)]:
            ix = good if f == -1 else good & (folds == f)
            if not ix.any():
                continue
            err = v[ix] - t[ix]
            rows.append(
                {
                    "probe": name,
                    "fold": f,
                    "n": int(ix.sum()),
                    "r2_log": r2_score(t[ix], v[ix]) if np.ptp(t[ix]) > 0 else np.nan,
                    "mae_log": np.abs(err).mean(),
                    "rmse_log": np.sqrt(np.mean(err**2)),
                }
            )
    frame = pd.DataFrame(rows)
    frame[frame.fold >= 0].to_csv(out / "probe_folds.csv", index=False)
    pooled = frame[frame.fold == -1].drop(columns="fold")
    pooled.to_csv(out / "probes.csv", index=False)
    print("OOF Ridge prediction of log1p(automatic volume in ml)")
    print(pooled.round(4).to_string(index=False))


def run(args):
    _, spec, ids, classes, folds, y, portal, diff, matrices, settings, ref = spatial.inputs(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "protocol.json").exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh --out")
    spec.update(
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seed=args.seed,
        epochs=args.epochs,
        weight=args.weight,
        methods=list(METHODS),
    )
    local.protect(out / "protocol.json", spec)
    t = matrices[0][:, 0]
    if np.isinf(t).any() or np.any(t <= 0):
        raise ValueError("Expected positive log1p volumes or NaN for empty masks")
    print(f"{len(ids)} patients, {np.isfinite(t).sum()} nonempty OOF masks, CPU")
    probs = np.full((len(METHODS), len(y), 4), np.nan)
    estimates, rows = {}, []
    for f, cfg in enumerate(settings):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        p, probes = fold(portal, diff, matrices, cfg, y, tr, va, args.seed + f, args.epochs, args.weight)
        np.testing.assert_allclose(p[0], ref[va], atol=1e-6, rtol=1e-5)
        np.testing.assert_array_equal(p[0].argmax(1), ref[va].argmax(1))
        probs[:, va] = p
        for name, v in probes.items():
            estimates.setdefault(name, np.full(len(y), np.nan))[va] = v
        scores = {
            name: float(f1_score(y[va], v.argmax(1), labels=range(4), average="macro", zero_division=0))
            for name, v in zip(METHODS, p)
        }
        rows.append(dict(fold=f, **scores))
        print(f"Fold {f} replay OK, macro-F1", {k: round(v, 4) for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(out / "fold_f1.csv", index=False)
    report_probes(out, ids, folds, t, estimates)
    regions.report(out, ids, classes, y, METHODS, probs, folds)
    comparison = out / "vs_adapter"
    comparison.mkdir(exist_ok=True)
    controls = ("adapter_control", "adversarial")
    regions.report(
        comparison, ids, classes, y, controls, probs[[METHODS.index(k) for k in controls]], folds
    )
    rows = []
    for name, p in zip(METHODS, probs):
        pred = p.argmax(1)
        for c, label in enumerate(classes):
            for group, mask in [
                ("<30", t < np.log1p(30)),
                ("30-100", (t >= np.log1p(30)) & (t < np.log1p(100))),
                (">=100", t >= np.log1p(100)),
                ("empty", ~np.isfinite(t)),
            ]:
                ix = (y == c) & mask
                if ix.any():
                    rows.append(
                        dict(
                            model=name,
                            diagnosis=label,
                            volume_ml=group,
                            n=int(ix.sum()),
                            recall=(pred[ix] == c).mean(),
                            **{"called_" + v: int((pred[ix] == j).sum()) for j, v in enumerate(classes)},
                        )
                    )
    pd.DataFrame(rows).to_csv(out / "by_size.csv", index=False)
    print("Exploratory fixed OOF masks. Post-transform probes measure remaining linear predictability.")
    print("Done", out)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--weight", type=float, default=0.2)
    args = parser.parse_args()
    if args.epochs < 1 or not np.isfinite(args.weight) or args.weight <= 0:
        parser.error("Use positive epochs and adversarial weight")
    args.out = args.out or args.work / "repr_debias"
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
