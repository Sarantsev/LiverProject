"""CPU-only paired RADAR study. Run from project root with PYTHONPATH=.
Each outer fold is saved atomically. Re-run the same command to resume.
The main endpoint is pooled macro-F1 after averaging OOF probabilities per patient.
"""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import yaml
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import radar_probe as radar
import train_radar_fusion as fusion
from liver_sppvr.train import metrics

CS = np.logspace(-4, 1, 11)
LAMBDAS = (0.01, 0.1, 1., 10., 100.)
MODELS = ("paper", "nested5", "concat4", "portal4", "static", "l2", "phase_l2", "pca_l2")
F1 = make_scorer(f1_score, average="macro", labels=range(4), zero_division=0)


def load_data(work, config):
    cfg = yaml.safe_load(config.read_text())
    names = cfg["classifier"]["class_names"]
    classes = radar.merged_class_names(names, radar.MERGE)
    if len(names) != 5 or len(classes) != 4:
        raise ValueError("Expected five original labels merging to four")
    man = pd.read_csv(cfg["data"]["manifest"], dtype={"patient_id": str})
    paths = radar.inputs(man, names).sort_index()
    labels = radar.labels_from_manifest(man, names)
    ids = paths.index.to_numpy(str)
    y5 = np.array([labels[p] for p in ids])
    merge = np.eye(4)[[classes.index(radar.MERGE.get(c, c)) for c in names]]
    features = {}
    for phase in radar.PHASES:
        vectors = []
        for pid, path in paths[phase].items():
            src = Path(path).resolve()
            dest = radar.cache_path(work, pid, phase, src)
            if not dest.is_file():
                raise FileNotFoundError(f"Missing RADAR cache for {pid}/{phase}: {dest}")
            v = np.load(dest, allow_pickle=False)
            if v.shape != (256,) or not np.isfinite(v).all():
                raise ValueError(f"Invalid embedding for {pid}/{phase}")
            vectors.append(v)
        features[phase] = np.stack(vectors).astype(np.float64)
    portal = features["portal"]
    diff = np.stack([features[p] - portal for p in fusion.EXTRA], axis=1)
    return ids, names, classes, y5, merge, np.hstack(list(features.values())), portal, diff


def probe(x, y, paper=False):
    # The published implementation scales once per outer fold. In the controls,
    # every candidate scaler is fitted separately inside the inner training split.
    if paper:
        model = make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=CS, cv=5, scoring="balanced_accuracy", max_iter=3000, n_jobs=1))
        model.fit(x, y)
        return model, float(model[-1].C_[0])
    search = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                          {"logisticregression__C": CS}, cv=5, n_jobs=1, error_score="raise",
                          scoring=F1 if len(np.unique(y)) == 4 else "balanced_accuracy")
    search.fit(x, y)
    return search.best_estimator_, float(search.best_estimator_[-1].C)


def static(base, diff, y, tr, va, seed):
    """Original Static, including the AdamW schedule from train_radar_fusion.py."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    head = fusion.PhaseCorrection(False)
    opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.01)
    logits = torch.tensor(base, dtype=torch.float32)
    d = torch.tensor(diff, dtype=torch.float32)
    z = (d - d[tr].mean(0)) / d[tr].std(0, unbiased=False).clamp_min(1e-6)
    target = torch.tensor(y, dtype=torch.long)
    for _ in range(30):
        for idx in torch.tensor(tr)[torch.randperm(len(tr), generator=rng)].split(32):
            pred, _ = head(logits[idx], None, z[idx])
            loss = torch.nn.functional.cross_entropy(pred, target[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return head(logits[va], None, z[va])[0].softmax(1).numpy()


def residual(x, base, y, penalties):
    """Minimize mean CE(base + XW) + 1/2 sum_j lambda_j ||W_j||^2."""
    target = np.eye(4)[y]
    penalty = np.repeat(penalties, x.shape[1] // len(penalties))[:, None]

    def objective(flat):
        w = flat.reshape(-1, 4)
        logp = log_softmax(base + x @ w, axis=1)
        loss = -(target * logp).sum() / len(y) + 0.5 * (penalty * w * w).sum()
        grad = x.T @ (np.exp(logp) - target) / len(y) + penalty * w
        return loss, grad.ravel()

    result = minimize(objective, np.zeros(x.shape[1] * 4), jac=True, method="L-BFGS-B",
                      options={"maxiter": 1000, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Residual optimization failed: {result.message}")
    return result.x.reshape(-1, 4)


def corrections(diff, base, y, tr, va, candidates):
    x = diff.reshape(len(diff), -1)
    scaler = StandardScaler().fit(x[tr])
    a, b = scaler.transform(x[tr]), scaler.transform(x[va])
    rank = max(k for k, _ in candidates)
    if rank:
        pca = PCA(n_components=rank, svd_solver="full").fit(a)
        pa, pb = pca.transform(a), pca.transform(b)
    for k, penalties in candidates:
        train, test = (pa[:, :k], pb[:, :k]) if k else (a, b)
        w = residual(train, base[tr], y[tr], penalties)
        yield softmax(base[va] + test @ w, axis=1)


def tune(diff, portal, y, tr):
    # Re-tune the portal classifier inside each correction split. Even the choice
    # of its C is independent of the patients scoring the correction.
    splits = [(tr[a], tr[b]) for a, b in StratifiedKFold(5).split(tr, y[tr])]
    limit = min(len(a) - 1 for a, _ in splits)
    ranks = sorted({min(limit, k) for k in (32, 64, 128)})
    grids = {
        "l2": [(0, (v,)) for v in LAMBDAS],
        "phase_l2": [(0, p) for p in product((0.1, 1., 10.), repeat=3)],
        "pca_l2": [(k, (v,)) for k in ranks for v in LAMBDAS],
    }
    candidates = list(dict.fromkeys(c for grid in grids.values() for c in grid))
    scores = {c: [] for c in candidates}
    for a, b in splits:
        model, _ = probe(portal[a], y[a])
        base = model.decision_function(portal)
        for c, prob in zip(candidates, corrections(diff, base, y, a, b, candidates)):
            scores[c].append(f1_score(y[b], prob.argmax(1), labels=range(4),
                                      average="macro", zero_division=0))
    return {name: max(grid, key=lambda c: np.mean(scores[c])) for name, grid in grids.items()}


def fit_fold(x, portal, diff, y5, merge, tr, va, seed):
    y = merge[y5].argmax(1)
    params, predictions = {}, {}
    for name in ("paper", "nested5", "concat4", "portal4"):
        five = name in ("paper", "nested5")
        features = portal if name == "portal4" else x
        model, c = probe(features[tr], (y5 if five else y)[tr], paper=name == "paper")
        prob = model.predict_proba(features[va])
        predictions[name] = prob @ merge if five else prob
        params[name] = {"C": c}
        if name == "portal4":
            base = model.decision_function(portal)
    predictions["static"] = static(base, diff, y, tr, va, seed)
    params["static"] = {"seed": seed}
    best = tune(diff, portal, y, tr)
    for name, prob in zip(best, corrections(diff, base, y, tr, va, list(best.values()))):
        predictions[name] = prob
        k, penalties = best[name]
        params[name] = {"rank": k, "lambda": penalties}
    return np.stack([predictions[name] for name in MODELS]), params


def bootstrap_f1(y, pred, draws, seed):
    """Same resampled patients for every method. Repeats are already averaged."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((len(y), len(pred), 4, 2))
    for c in range(4):
        actual = (y == c).astype(float)
        called = (pred.T == c)
        counts[:, :, c, 0] = 2 * actual[:, None] * called
        counts[:, :, c, 1] = actual[:, None] + called
    scores = []
    for start in range(0, draws, 256):
        weights = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=min(256, draws - start))
        totals = (weights @ counts.reshape(len(y), -1)).reshape(len(weights), len(pred), 4, 2)
        scores.append((totals[..., 0] / totals[..., 1].clip(min=1)).mean(-1))
    return np.vstack(scores)


def summarize(out, ids, classes, y, oof, fold_ids, draws, seed):
    expected = len(ids)
    if not np.isfinite(oof).all() or (oof < 0).any() or not np.allclose(oof.sum(-1), 1):
        raise ValueError("Incomplete OOF probabilities")
    averaged = oof.mean(axis=0)
    labels = np.asarray(classes)
    boot = bootstrap_f1(y, averaged.argmax(-1), draws, seed)
    summary, per_class, repeats = [], [], []
    for j, name in enumerate(MODELS):
        root = out / name
        root.mkdir(exist_ok=True)

        def table(p):
            return pd.DataFrame(dict(patient_id=ids, true=labels[y], pred=labels[p.argmax(1)],
                                     **dict(zip(["p_" + c for c in classes], p.T))))

        frames = []
        for r, probs in enumerate(oof[:, j]):
            frames.append(table(probs).assign(repeat=r, fold=fold_ids[r]))
            m = metrics.cls_metrics(y, probs.argmax(1), probs, 4)
            repeats.append(dict(model=name, repeat=r, **{k: m[k] for k in metrics.SUMMARY_KEYS}))
        pd.concat(frames).to_csv(root / "oof.csv", index=False)
        p = averaged[j]
        table(p).to_csv(root / "per_patient.csv", index=False)
        m = metrics.cls_metrics(y, p.argmax(1), p, 4)
        pd.DataFrame(m["confusion"], index=classes, columns=classes).to_csv(root / "confusion_total.csv")
        lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
        summary.append(dict(model=name, patients=expected, **{k: m[k] for k in metrics.SUMMARY_KEYS},
                            f1_low=lo, f1_high=hi))
        for c, label in enumerate(classes):
            per_class.append(dict(model=name, diagnosis=label, n=int((y == c).sum()),
                                  **{k: m["per_" + k][c] for k in ("sens", "spec", "f1", "auc")}))
    deltas = []
    for ref in ("paper", "portal4", "concat4", "static"):
        i = MODELS.index(ref)
        for j, name in enumerate(MODELS):
            if i == j:
                continue
            lo, hi = np.quantile(boot[:, j] - boot[:, i], [0.025, 0.975])
            deltas.append(dict(model=name, reference=ref,
                               delta_macro_f1=summary[j]["macro_f1"] - summary[i]["macro_f1"],
                               low=lo, high=hi))
    for name, rows in (("per_class", per_class), ("per_repeat", repeats),
                       ("paired_f1", deltas), ("summary", summary)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    print("\nPooled OOF after averaging probabilities across repeats")
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    print("\nPaired macro-F1 differences vs paper (95% patient bootstrap CI)")
    print(pd.DataFrame(deltas).query("reference == 'paper'").round(4).to_string(index=False))
    print(f"Done: {out}")


def run(args):
    work = args.work.resolve()
    out = args.out or work / "repeated_cv"
    ids, names, classes, y5, merge, x, portal, diff = load_data(work, args.config)
    y = merge[y5].argmax(1)
    if np.bincount(y5).min() < 10:
        raise ValueError("Need at least 10 patients per original class for nested 5-fold CV")
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=args.seed)
    folds = list(cv.split(ids, y5))
    fold_ids = np.full((args.repeats, len(ids)), -1)
    for i, (tr, va) in enumerate(folds):
        r, f = divmod(i, 5)
        if np.intersect1d(tr, va).size or (fold_ids[r, va] >= 0).any():
            raise ValueError("Overlapping patients")
        fold_ids[r, va] = f
    if (fold_ids < 0).any():
        raise ValueError("Missing validation patient")
    print(f"RADAR cache OK: {len(ids)} patients, {len(folds)} folds, CPU, {out}", flush=True)
    print(dict(zip(names, np.bincount(y5).tolist())), flush=True)
    if args.check_only:
        return
    sources = [__file__, radar.__file__, fusion.__file__, metrics.__file__]
    protocol = dict(seed=args.seed, repeats=args.repeats, bootstrap=args.bootstrap,
                    models=list(MODELS), classes=classes, original=names, phase_order=list(fusion.EXTRA),
                    patients=ids.tolist(), y5=y5.tolist(), folds=fold_ids.tolist(),
                    features_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                    code_sha256=hashlib.sha256(b"".join(Path(p).read_bytes() for p in sources)).hexdigest(),
                    versions=[str(v.__version__) for v in (np, scipy, sklearn, torch)])
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError("Protocol, data or code changed. Choose a new --out directory.")
    else:
        if any(out.iterdir()):
            raise ValueError("Unrecognized result directory. Choose an empty --out.")
        path.write_text(json.dumps(protocol, indent=2))
    oof = np.full((args.repeats, len(MODELS), len(ids), 4), np.nan)
    settings, scores = [], []
    for i, (tr, va) in enumerate(folds):
        r, f = divmod(i, 5)
        dest = out / f"repeat{r}_fold{f}.npz"
        resumed = dest.exists()
        print(f"[{i+1}/{len(folds)}] repeat={r} fold={f} {'resume' if resumed else 'fit'}", flush=True)
        if not resumed:
            pred, params = fit_fold(x, portal, diff, y5, merge, tr, va, args.seed + i)
            if not np.isfinite(pred).all() or not np.allclose(pred.sum(-1), 1) or (pred < 0).any():
                raise ValueError("Invalid predictions")
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, val=va, probs=pred, params=json.dumps(params))
            tmp.replace(dest)
        with np.load(dest, allow_pickle=False) as saved:
            if not np.array_equal(saved["val"], va):
                raise ValueError(f"Wrong validation set in {dest}")
            pred = saved["probs"]
            params = json.loads(saved["params"].item())
        oof[r][:, va] = pred
        settings.append(dict(repeat=r, fold=f, **params))
        for name, p in zip(MODELS, pred):
            m = metrics.cls_metrics(y[va], p.argmax(1), p, 4)
            scores.append(dict(repeat=r, fold=f, model=name, **{k: m[k] for k in metrics.SUMMARY_KEYS}))
        print("macro-F1 " + " ".join(f"{s['model']}={s['macro_f1']:.4f}" for s in scores[-len(MODELS):]),
              flush=True)
        pd.DataFrame(scores).to_csv(out / "fold_metrics.csv", index=False)
        (out / "parameters.json").write_text(json.dumps(settings, indent=2))
    summarize(out, ids, classes, y, oof, fold_ids, args.bootstrap, args.seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="RADAR root containing features/")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path, help="Default: WORK/repeated_cv")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--check-only", action="store_true", help="Validate cohort and cache without fitting")
    args = parser.parse_args()
    if args.repeats < 1 or args.bootstrap < 1 or args.seed < 0:
        parser.error("Positive repeats and bootstrap count, nonnegative seed required")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
