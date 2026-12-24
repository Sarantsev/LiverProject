"""CPU size-bias screen using the original Expanded2 OOF masks and fold settings.

Only the local correction changes. Group balancing and Group DRO operate on
nonempty masks, separately for each available local branch. The matched analysis
uses labels only after prediction. No expert volumes or test-time diagnoses.
"""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import train_radar_spatial as spatial
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from train_radar_spatial import local, regions, rr

METHODS = (
    "expanded2",
    "size_only",
    "remove_size",
    "remove_shape",
    "intensity_only",
    "residualized",
    "size_balanced",
    "group_dro",
)
BINS = ("<30", "30-100", ">=100", "empty")
CORE = list(local.FIELDS)
FULL = CORE + regions.groups(False)["expanded2"]


def size_groups(volume):
    return np.where(volume > 0, np.searchsorted([30.0, 100.0], volume, side="right"), 3)


def design(matrix, train, method):
    """Fit transforms on eligible training patients. Preserve the core-only fallback."""
    names = CORE if matrix.shape[1] == len(CORE) else FULL
    good = np.isfinite(matrix).all(1)
    valid = train[good[train]]
    if not len(valid):
        raise ValueError("No training masks for local correction")
    cols = np.arange(len(names))
    if method in ("remove_size", "residualized"):
        cols = cols[1:]
    elif method == "remove_shape":
        cols = cols[6:]
    elif method == "intensity_only":
        cols = [
            i
            for i, n in enumerate(names)
            if n.startswith("hu_")
            or n
            in {
                "entropy",
                "expanded2_mean",
                "expanded2_std",
                "expanded2_p10",
                "expanded2_median",
                "expanded2_p90",
                "expanded2_entropy",
            }
        ]
    x = matrix[:, cols].copy()
    if method == "residualized":
        size = np.column_stack((np.ones(len(x)), matrix[:, 0]))
        coef = np.linalg.lstsq(size[valid], x[valid], rcond=None)[0]
        x -= size @ coef
    z = np.zeros_like(x)
    z[good] = StandardScaler().fit(x[valid]).transform(x[good]).clip(-5, 5)
    return z, good, valid


def grouped_fit(x, base, y, groups, penalty, robust):
    """Equal mean CE across observed groups or exact minimax CE via epigraph."""
    membership = (np.unique(groups)[:, None] == groups).astype(float)
    membership /= membership.sum(1, keepdims=True)
    target = np.eye(4)[y]

    def losses(w):
        lp = log_softmax(base + x @ w.reshape(-1, 4), axis=1)
        return membership @ -(lp * target).sum(1)

    def jacobian(w):
        err = softmax(base + x @ w.reshape(-1, 4), axis=1) - target
        return membership @ (x[:, :, None] * err[:, None, :]).reshape(len(x), -1)

    w = np.zeros(x.shape[1] * 4)
    if robust:

        def obj(v):
            return v[-1] + penalty * (v[:-1] @ v[:-1]) / 2, np.r_[penalty * v[:-1], 1.0]

        constraint = {
            "type": "ineq",
            "fun": lambda v: v[-1] - losses(v[:-1]),
            "jac": lambda v: np.column_stack((-jacobian(v[:-1]), np.ones(len(membership)))),
        }
        res = minimize(
            obj,
            np.r_[w, losses(w).max()],
            jac=True,
            method="SLSQP",
            constraints=constraint,
            options={"maxiter": 1000, "ftol": 1e-9},
        )
        if constraint["fun"](res.x).min() < -1e-6:
            raise RuntimeError("Infeasible Group DRO solution")
        w = res.x[:-1]
    else:

        def mean_obj(v):
            return losses(v).mean() + penalty * (v @ v) / 2, jacobian(v).mean(0) + penalty * v

        res = minimize(
            mean_obj, w, jac=True, method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-10}
        )
        w = res.x
    if not res.success or not np.isfinite(w).all():
        raise RuntimeError(f"Group optimization failed: {res.message}")
    return w.reshape(-1, 4)


def fit_fold(portal, diff, matrices, cfg, y, tr, va):
    global_logits, original = spatial.base_logits(portal, diff, matrices, cfg, y, tr)
    result = [softmax(original[va], axis=1)]
    core = matrices[0]
    # Both features are physical volumes, including zero for an empty prediction.
    total = np.expm1(np.nan_to_num(core[:, 0], nan=0.0))
    largest = total * np.nan_to_num(core[:, 2], nan=0.0)
    sizes = np.log1p(np.column_stack((total, largest)))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    model.fit(sizes[tr], y[tr])
    result.append(model.predict_proba(sizes[va]))
    groups = 4 * y + size_groups(total)
    for method in METHODS[2:]:
        logits = global_logits.copy()
        for matrix, key in zip(matrices, ("local_l2", "expanded_l2")):
            z, good, valid = design(matrix, tr, method)
            x, b, t = z[valid], global_logits[valid], y[valid]
            if method in ("size_balanced", "group_dro"):
                w = grouped_fit(x, b, t, groups[valid], cfg[key], method == "group_dro")
            else:
                w = rr.residual(x, b, t, (cfg[key],))
            logits[good] = global_logits[good] + z[good] @ w
        result.append(softmax(logits[va], axis=1))
    return np.stack(result)


def match(volume, folds, y, icc, meta, ratio):
    """Maximize number of same-fold pairs, then minimize total log-volume distance."""
    pairs = []
    for f in np.unique(folds):
        valid = (volume > 0) & (folds == f)
        a, b = [np.flatnonzero(valid & (y == label)) for label in (icc, meta)]
        if not len(a) or not len(b):
            continue
        d = abs(np.log(volume[a, None]) - np.log(volume[b]))
        limit = np.log(ratio) + 1e-12
        i, j = linear_sum_assignment(np.where(d <= limit, d, (len(a) + 1) * (1 + limit)))
        pairs.extend((a[r], b[c]) for r, c in zip(i, j) if d[r, c] <= limit)
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def analysis(out, ids, classes, folds, y, volume, probs, ratio):
    icc, meta = classes.index("ICC"), classes.index("Metastasis")
    bins = size_groups(volume)
    counts = []
    for f in range(5):
        for c, label in enumerate(classes):
            for k, name in enumerate(BINS):
                mask = (y == c) & (bins == k)
                counts.append(
                    {
                        "fold": f,
                        "diagnosis": label,
                        "volume_ml": name,
                        "train": int((mask & (folds != f)).sum()),
                        "validation": int((mask & (folds == f)).sum()),
                    }
                )
    pd.DataFrame(counts).to_csv(out / "group_counts.csv", index=False)
    pairs = match(volume, folds, y, icc, meta, ratio)
    a, b = pairs.T
    pd.DataFrame(
        {
            "fold": folds[a],
            "icc_id": ids[a],
            "meta_id": ids[b],
            "icc_ml": volume[a],
            "meta_ml": volume[b],
            "ratio": np.maximum(volume[a] / volume[b], volume[b] / volume[a]),
        }
    ).to_csv(out / "pairs.csv", index=False)
    by_size, matched = [], []
    for name, p in zip(METHODS, probs):
        pred = p.argmax(1)
        for c, label in enumerate(classes):
            for k, group in enumerate(BINS):
                ix = (bins == k) & (y == c)
                if ix.any():
                    by_size.append(
                        dict(
                            model=name,
                            diagnosis=label,
                            volume_ml=group,
                            n=int(ix.sum()),
                            recall=(pred[ix] == c).mean(),
                            **{"called_" + l: int((pred[ix] == j).sum()) for j, l in enumerate(classes)},
                        )
                    )
        if len(a):
            # Retain four-way predictions. HCC and HH calls still count as errors.
            matched.append(
                {
                    "model": name,
                    "pairs": len(a),
                    "accuracy": (pred[pairs] == y[pairs]).mean(),
                    "ICC_recall": (pred[a] == icc).mean(),
                    "Meta_recall": (pred[b] == meta).mean(),
                    "ICC_to_Meta": (pred[a] == meta).sum(),
                    "Meta_to_ICC": (pred[b] == icc).sum(),
                    "delta_accuracy": (pred[pairs] == y[pairs]).mean()
                    - (probs[0].argmax(1)[pairs] == y[pairs]).mean(),
                }
            )
    pd.DataFrame(by_size).to_csv(out / "by_size.csv", index=False)
    table = pd.DataFrame(
        matched,
        columns=[
            "model",
            "pairs",
            "accuracy",
            "ICC_recall",
            "Meta_recall",
            "ICC_to_Meta",
            "Meta_to_ICC",
            "delta_accuracy",
        ],
    )
    table.to_csv(out / "matched.csv", index=False)
    print(f"Size matched: {len(a)} pairs, max ratio {ratio}, four-class predictions")
    print(table.round(4).to_string(index=False))


def run(args):
    _, protocol, ids, classes, folds, y, portal, diff, matrices, settings, ref = spatial.inputs(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "protocol.json").exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh --out")
    protocol.update(
        size_script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        max_ratio=args.max_ratio,
        methods=list(METHODS),
    )
    local.protect(out / "protocol.json", protocol)
    volume = np.expm1(np.nan_to_num(matrices[0][:, 0], nan=0.0))
    print(f"Exploratory fixed OOF masks: {len(ids)} patients, {(volume == 0).sum()} empty")
    probs = np.full((len(METHODS), len(ids), 4), np.nan)
    rows = []
    for f, cfg in enumerate(settings):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        p = fit_fold(portal, diff, matrices, cfg, y, tr, va)
        np.testing.assert_allclose(p[0], ref[va], atol=1e-6, rtol=1e-5)
        np.testing.assert_array_equal(p[0].argmax(1), ref[va].argmax(1))
        probs[:, va] = p
        scores = {
            m: float(f1_score(y[va], v.argmax(1), labels=range(4), average="macro", zero_division=0))
            for m, v in zip(METHODS, p)
        }
        rows.append(dict(fold=f, **scores))
        print(f"Fold {f} Expanded2 replay OK", {k: round(v, 4) for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(out / "fold_f1.csv", index=False)
    regions.report(out, ids, classes, y, METHODS, probs, folds)
    analysis(out, ids, classes, folds, y, volume, probs, args.max_ratio)
    print("Done", out)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-ratio", type=float, default=1.25)
    args = parser.parse_args()
    if not np.isfinite(args.max_ratio) or args.max_ratio < 1:
        parser.error("Expected a finite --max-ratio >= 1")
    args.out = args.out or args.work / "size_debias"
    with threadpool_limits(limits=1):
        run(args)
