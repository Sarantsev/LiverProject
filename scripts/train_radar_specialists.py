"""Five ICC vs Metastasis specialists on the exploratory expanded2 OOF cohort.
Run from the project root with PYTHONPATH=. and the RADAR environment.
Only frozen four-phase embeddings and cached radiomics are used for training.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import train_radar_regions as regions
from train_radar_regions import local, rr

BASE = "expanded2"
METHODS = ("A_radar", "B_local", "C_subtraction", "D_combined", "E_xgb")
OUTPUTS = (BASE, *METHODS, "inner_selected")
ALPHAS = (0., .25, .5, .75, 1.)
CS = (.001, .01, .1, 1., 10.)
TREES = tuple((k, depth) for k in (5, 10, 20, 50) for depth in (2, 3))


def load(work, config):
    src, multi = work/"local_screen", work/"regions_multi"
    ids, _, classes, y5, merge, x, portal, diff = rr.load_data(work, config)
    spec = json.loads((src/"protocol.json").read_text())
    if (spec["mode"] != "screen" or spec["patients"] != ids.tolist()
            or spec["labels"] != y5.tolist() or spec["classes"] != classes
            or spec["features"] != hashlib.sha256(x.tobytes()).hexdigest()):
        raise ValueError("RADAR features or cohort differ from local_screen")
    if json.loads((multi/"protocol.json").read_text())["mode"] != "multi":
        raise ValueError("Run the multi experiment first")
    y = merge[y5].argmax(1)

    def read(path):
        frame = pd.read_csv(path, dtype={"patient_id": str}).set_index("patient_id")
        if not frame.index.is_unique or set(frame.index) != set(ids):
            raise ValueError(f"Patient mismatch in {path}")
        return frame.loc[ids]

    ref = read(multi/BASE/"per_patient.csv")
    orig = read(src/regions.BASE/"oof.csv")
    folds = ref.fold.to_numpy()
    if set(folds) != set(range(5)) or not np.array_equal(folds, orig.fold):
        raise ValueError("Inconsistent patient folds")
    for frame in (ref, orig):
        if not np.array_equal(frame.true, np.asarray(classes)[y]):
            raise ValueError("Mismatched diagnosis labels")
    base = ref[["p_"+c for c in classes]].to_numpy(float)
    if not np.allclose(base.sum(1), 1) or not np.isfinite(base).all() or (base < 0).any():
        raise ValueError("Invalid baseline probabilities")
    for f in range(5):
        va = np.flatnonzero(folds == f)
        with np.load(multi/f"fold{f}.npz", allow_pickle=False) as saved:
            if not np.array_equal(saved["val"], va) or not np.allclose(saved["p"][1], base[va]):
                raise ValueError(f"expanded2 checkpoint mismatch for fold {f}")
    lesion = read(src/"local.csv")[list(local.FIELDS)]
    groups = regions.groups(True)
    region = read(multi/"features.csv")[sorted(set(sum(groups.values(), [])))]
    qc = read(multi/"qc.csv")
    if not qc.status.isin(["ok", "registration_failed", "empty"]).all():
        raise ValueError("Unknown radiomics QC status")
    # Do not impute registration failures or supply QC/diagnosis metadata as features.
    region.loc[qc.status != "ok", groups["subtraction"] + groups["native"]] = np.nan
    region.loc[qc.status == "empty", :] = np.nan
    expanded = pd.concat([lesion, region[groups["expanded2"]]], axis=1)
    all_local = pd.concat([lesion, region], axis=1)
    matrices = dict(A_radar=x, B_local=expanded.to_numpy(float),
                    C_subtraction=region[groups["subtraction"]].to_numpy(float),
                    D_combined=np.column_stack([x, all_local.to_numpy(float)]),
                    E_xgb=all_local.to_numpy(float))
    return ids, classes, y, folds, base, portal, diff, matrices, list(all_local.columns)


def blend(base, q, alpha, pair):
    """q is P(ICC | ICC or metastasis). Missing scores and alpha=0 preserve baseline."""
    out = base.copy()
    if alpha == 0:
        return out
    icc, meta = pair
    good = np.isfinite(q)
    mass = base[good, icc] + base[good, meta]
    out[good, icc] = np.clip((1-alpha)*base[good, icc] + alpha*mass*q[good], 0, mass)
    out[good, meta] = mass - out[good, icc]
    return out


def binary(x, y, train, test, pair, grid, tree):
    """Train only on the pair. Score every eligible test patient without consulting their label."""
    good = np.isfinite(x).all(1)
    tr = train[good[train] & np.isin(y[train], pair)]
    va = test[good[test]]
    target = (y[tr] == pair[0]).astype(int)
    if np.bincount(target, minlength=2).min() < 2:
        raise ValueError("Too few eligible examples of ICC or Metastasis. Check regions_multi/qc.csv")
    result = np.full((len(grid), len(test)), np.nan)
    selected = []
    if not len(va):
        return result, selected, len(tr)
    if tree:
        import xgboost as xgb
        keep = np.flatnonzero(np.ptp(x[tr], axis=0) > 0)
        if len(keep):
            with np.errstate(divide="ignore", invalid="ignore"):
                scores = f_classif(x[tr][:, keep], target)[0]
            order = keep[np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")]
    else:
        scaler = StandardScaler().fit(x[tr])
        a, b = scaler.transform(x[tr]), scaler.transform(x[va])
    for j, hp in enumerate(grid):
        if tree:
            if not len(keep):
                continue
            k, depth = hp
            cols = order[:k]
            selected = cols.tolist()
            data = xgb.DMatrix(x[tr][:, cols], label=target, nthread=1)
            model = xgb.train(dict(objective="binary:logistic", tree_method="hist",
                                   max_depth=depth, eta=.05, reg_lambda=2., seed=2023, nthread=1),
                              data, num_boost_round=80)
            prob = model.predict(xgb.DMatrix(x[va][:, cols], nthread=1))
        else:
            model = LogisticRegression(C=hp, max_iter=3000).fit(a, target)
            prob = model.predict_proba(b)[:, 1]
        result[j, good[test]] = prob
    return result, selected, len(tr)


def select(base, y, predictions, pair):
    """Maximize pooled inner four-class macro-F1. Prefer smaller alpha on ties."""
    best = (-1., 0., 0)
    for alpha in ALPHAS:
        for j, q in enumerate(predictions):
            p = blend(base, q, alpha, pair)
            score = f1_score(y, p.argmax(1), labels=range(4), average="macro", zero_division=0)
            if score > best[0]:
                best = (float(score), alpha, j)
    return best


def fit_fold(portal, diff, matrices, y, base, tr, va, pair, columns):
    # Saved outer OOF predictions for training patients are unsuitable for tuning:
    # their training sets can contain the current outer validation cases.
    inner_base = np.full_like(base, np.nan)
    grids = {m: TREES if m == "E_xgb" else CS for m in METHODS}
    oof = {m: np.full((len(grids[m]), len(y)), np.nan) for m in METHODS}
    for j, (a, b) in enumerate(StratifiedKFold(5).split(tr, y[tr])):
        fit_ids, hold = tr[a], tr[b]
        inner_base[hold] = local.fit(portal, diff, matrices["B_local"], y, fit_ids, hold)[0][1]
        for name, grid in grids.items():
            scores, _, _ = binary(matrices[name], y, fit_ids, hold, pair, grid, name == "E_xgb")
            oof[name][:, hold] = scores
        print(f"  inner {j+1}/5 complete", flush=True)
    if not np.isfinite(inner_base[tr]).all():
        raise ValueError("Incomplete inner baseline predictions")
    preds = {BASE: base[va]}
    params = {}
    for name, grid in grids.items():
        score, alpha, idx = select(inner_base[tr], y[tr], oof[name][:, tr], pair)
        hp = grid[idx]
        q, selected, n = binary(matrices[name], y, tr, va, pair, [hp], name == "E_xgb")
        preds[name] = blend(base[va], q[0], alpha, pair)
        params[name] = dict(inner_f1=score, alpha=alpha, train_pair=n,
                            fallback=int(np.isnan(q[0]).sum()))
        if name == "E_xgb":
            params[name].update(k=hp[0], depth=hp[1], features=[columns[c] for c in selected])
        else:
            params[name]["C"] = hp
    winner = max(METHODS, key=lambda m: (params[m]["inner_f1"], -params[m]["alpha"]))
    params["inner_selected"] = winner if params[winner]["alpha"] else BASE
    preds["inner_selected"] = preds[params["inner_selected"]]
    return np.stack([preds[m] for m in OUTPUTS]), params


def run(args):
    try:
        import xgboost
    except ImportError as exc:
        raise SystemExit("Install xgboost-cpu==2.1.4 in the Linux RADAR environment") from exc
    work = args.work.resolve()
    ids, classes, y, folds, base, portal, diff, matrices, columns = load(work, args.config)
    pair = classes.index("ICC"), classes.index("Metastasis")
    print(f"Exploratory screen: {len(y)} patients, {np.isin(y, pair).sum()} in pair. "
          f"expanded2 macro-F1={f1_score(y, base.argmax(1), average='macro'):.4f}", flush=True)
    for name, x in matrices.items():
        print(f"{name}: {x.shape[1]} features, {np.isfinite(x).all(1).sum()} eligible")
    if args.check_only:
        return
    out = args.out or work/"specialists"
    out.mkdir(parents=True, exist_ok=True)
    if not (out/"protocol.json").exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh --out directory")
    digest = hashlib.sha256()
    for source in (__file__, local.__file__, rr.__file__, regions.__file__, rr.radar.__file__):
        digest.update(Path(source).read_bytes())
    for x in (y, folds, base, *matrices.values()):
        digest.update(x.tobytes())
    local.protect(out/"protocol.json", dict(patients=ids.tolist(), classes=classes, sha256=digest.hexdigest(),
                  xgboost=xgboost.__version__, sklearn=rr.sklearn.__version__, numpy=np.__version__))
    oof = np.full((len(OUTPUTS), len(y), 4), np.nan)
    settings, scores = [], []
    for f in range(5):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        dest = out/f"fold{f}.npz"
        print(f"[{f+1}/5] {'resume' if dest.exists() else 'fit'}", flush=True)
        if not dest.exists():
            p, params = fit_fold(portal, diff, matrices, y, base, tr, va, pair, columns)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, p=p, val=va, params=json.dumps(params))
            tmp.replace(dest)
        with np.load(dest, allow_pickle=False) as data:
            if not np.array_equal(va, data["val"]):
                raise ValueError("Wrong validation patients")
            oof[:, va] = data["p"]
            params = json.loads(data["params"].item())
        settings.append(dict(fold=f, **params))
        row = {m: f1_score(y[va], p[va].argmax(1), labels=range(4), average="macro",
                           zero_division=0) for m, p in zip(OUTPUTS, oof)}
        scores.append(dict(fold=f, **row))
        print("Macro-F1", {m: round(v, 4) for m, v in row.items()}, "choice:", params["inner_selected"])
        pd.DataFrame(scores).to_csv(out/"fold_f1.csv", index=False)
        (out/"parameters.json").write_text(json.dumps(settings, indent=2))
    other = [k for k in range(4) if k not in pair]
    if not np.all(oof[:, :, other] == base[:, other]) or not np.allclose(
            oof[:, :, list(pair)].sum(-1), base[:, list(pair)].sum(-1)):
        raise ValueError("Specialist changed probability mass outside ICC/Metastasis")
    regions.report(out, ids, classes, y, OUTPUTS, oof, folds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-only", action="store_true")
    rr.torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
