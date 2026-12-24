"""Nested decision-rule screen on the existing Expanded2 OOF-mask protocol."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import expanded2
import train_radar_spatial as spatial

NAMES = ("expanded2", "logit_bias", "vector_scaling", "balanced_stack", "macro_f1_bias", "pair_cost")


def logits(p):
    return np.log(np.clip(p, 1e-15, 1.))


def calibrate(x, y, vector):
    """Fit regularized cross-entropy on inner OOF log probabilities."""
    def loss(params):
        scale, bias = params[:4], params[4:]
        logp = log_softmax(x*scale + bias, axis=1)
        error = (np.exp(logp) - np.eye(4)[y])/len(y)
        delta = params - identity
        grad = np.r_[(error*x).sum(0), error.sum(0)]
        return -logp[np.arange(len(y)), y].mean() + .01*(delta@delta), grad + .02*delta

    identity = np.r_[np.ones(4), np.zeros(4)]
    bounds = [(.25, 4.) if vector else (1., 1.)]*4 + [(-2., 2.)]*4
    result = minimize(loss, identity, jac=True, bounds=bounds, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:4], result.x[4:]


def tune_bias(x, y, anchor):
    """Bounded search on three free logit offsets, preferring smaller shifts on ties."""
    grid = np.array(list(itertools.product(np.arange(-5, 6)*.1, repeat=3)))
    bias = np.insert(grid, anchor, 0., axis=1)
    bias = bias[np.argsort((bias**2).sum(1), kind="stable")]
    pred = (x[None] + bias[:, None]).argmax(2)
    total = np.zeros(len(bias))
    for c in range(4):
        called = pred == c
        actual = y == c
        total += 2*(called & actual).sum(1)/(called.sum(1)+actual.sum()).clip(min=1)
    return bias[total.argmax()]


def tune_cost(p, y, icc, meta):
    """Minimize expected cost. Rows=true, columns=decision. Unit cost is the first tie."""
    best = -1
    for a, b in itertools.product((1., 1.1, 1.25, 1.5), repeat=2):
        cost = 1. - np.eye(4)
        cost[icc, meta], cost[meta, icc] = a, b
        score = f1_score(y, (p @ cost).argmin(1), average="macro")
        if score > best:
            best, chosen = score, cost
    return chosen


def rules(inner, y, test, classes):
    # Only inner labels are available here. Test rows never contribute to fitting.
    x, z = logits(inner), logits(test)
    probs = [test]
    params = {}
    for name in ("logit_bias", "vector_scaling"):
        scale, bias = calibrate(x, y, name == "vector_scaling")
        params[name] = dict(scale=scale.tolist(), bias=bias.tolist())
        probs.append(softmax(z*scale + bias, axis=1))
    stack = LogisticRegression(C=.1, class_weight="balanced", max_iter=3000).fit(x, y)
    params["balanced_stack"] = dict(coef=stack.coef_.tolist(), intercept=stack.intercept_.tolist())
    probs.append(stack.predict_proba(z))
    icc, meta = classes.index("ICC"), classes.index("Metastasis")
    shift = tune_bias(x, y, meta)
    costs = tune_cost(inner, y, icc, meta)
    params.update(macro_f1_bias=shift.tolist(), pair_cost=costs.tolist())
    # These last two rules change decisions only. Preserve original probabilities for AUC.
    pred = [p.argmax(1) for p in probs] + [(z+shift).argmax(1), (test @ costs).argmin(1)]
    return np.stack(probs + [test, test]), np.stack(pred), params


def fold_predictions(portal, diff, matrices, cfg, y, tr, va, classes, reference):
    def predict(a, b):
        head = expanded2.fit_head(portal, diff, matrices, cfg, y, a)
        return expanded2.predict_head(head, portal[b], diff[b], [m[b] for m in matrices])

    if np.intersect1d(tr, va).size or np.bincount(y[tr], minlength=4).min() < 5:
        raise ValueError("Invalid outer split or insufficient examples for inner CV")
    test = predict(tr, va)
    np.testing.assert_allclose(test, reference, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(test.argmax(1), reference.argmax(1))
    inner = np.full((len(tr), 4), np.nan)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    for a, b in cv.split(tr, y[tr]):
        inner[b] = predict(tr[a], tr[b])
    if not np.isfinite(inner).all():
        raise ValueError("Incomplete inner predictions")
    return rules(inner, y[tr], reference, classes)


def report(out, ids, classes, folds, y, probs, pred):
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(2), 1) or (pred < 0).any():
        raise ValueError("Incomplete outer predictions")
    boot = spatial.rr.bootstrap_f1(y, pred, 5000, 42)
    labels = np.asarray(classes)
    icc, meta, hh = [classes.index(k) for k in ("ICC", "Metastasis", "HH")]
    rows, by_class = [], []
    for j, name in enumerate(NAMES):
        p, called = probs[j], pred[j]
        metrics = spatial.rr.metrics.cls_metrics(y, called, p, 4)
        cm = np.array(metrics["confusion"])
        low, high = np.quantile(boot[:,j]-boot[:,0], [.025,.975])
        base = rows[0]["macro_f1"] if rows else metrics["macro_f1"]
        rows.append(dict(model=name, **{k: metrics[k] for k in spatial.rr.metrics.SUMMARY_KEYS},
                         delta_f1=metrics["macro_f1"]-base, low=low, high=high,
                         ICC_sens=metrics["per_sens"][icc], ICC_to_Meta=cm[icc,meta],
                         Meta_to_ICC=cm[meta,icc], malignant_to_HH=cm[:,hh].sum()-cm[hh,hh],
                         corrected=((pred[0]!=y)&(called==y)).sum(),
                         lost=((pred[0]==y)&(called!=y)).sum()))
        for c, label in enumerate(classes):
            by_class.append(dict(model=name, diagnosis=label,
                                 **{k: metrics["per_"+k][c] for k in ("sens","spec","f1","auc")}))
        folder = out/name
        folder.mkdir(exist_ok=True)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(folder/"confusion_total.csv")
        pd.DataFrame(dict(patient_id=ids, fold=folds, true=labels[y], pred=labels[called],
                          **{"p_"+label: p[:,i] for i,label in enumerate(classes)})).to_csv(
                              folder/"per_patient.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out/"summary.csv", index=False)
    pd.DataFrame(by_class).to_csv(out/"per_class.csv", index=False)
    print(table.round(4).to_string(index=False))
    print("Exploratory paired 95% patient intervals, no multiple comparison adjustment.")
    print("macro_f1_bias and pair_cost preserve Expanded2 probabilities. Use pred for decisions.")


def run(args):
    _, protocol, ids, classes, folds, y, portal, diff, matrices, settings, ref = spatial.inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out/"protocol.json").exists() and any(args.out.iterdir()):
        raise ValueError("Choose an empty output folder")
    protocol.update(classes=classes, methods=list(NAMES), code=hashlib.sha256(
        Path(__file__).read_bytes()+Path(expanded2.__file__).read_bytes()).hexdigest())
    spatial.local.protect(args.out/"protocol.json", protocol)
    p = np.full((len(NAMES), len(ids), 4), np.nan)
    pred = np.full(p.shape[:2], -1, dtype=int)
    scores = []
    print(f"Expanded2 decision rules: {len(ids)} patients, 5 outer x 5 inner folds")
    for f in range(5):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        p[:,va], pred[:,va], params = fold_predictions(
            portal, diff, matrices, settings[f], y, tr, va, classes, ref[va])
        (args.out/f"rules_fold{f}.json").write_text(json.dumps(
            dict(classes=classes, fold=f, rules=params), indent=2, allow_nan=False))
        row = {name: f1_score(y[va], called[va], average="macro")
               for name, called in zip(NAMES, pred)}
        scores.append(dict(fold=f, **row))
        print(f"Fold {f} baseline verified, macro-F1", {k: round(v,4) for k,v in row.items()}, flush=True)
    pd.DataFrame(scores).to_csv(args.out/"fold_f1.csv", index=False)
    report(args.out, ids, classes, folds, y, p, pred)
    print("Done:", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.out = (args.out or args.work/"decision_rules").resolve()
    with threadpool_limits(limits=1):
        run(args)
