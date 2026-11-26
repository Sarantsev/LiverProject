"""Compare fixed 50/50 four-phase RADAR + K with each model and portal RADAR on shared OOF cases."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from liver_sppvr.train.metrics import SUMMARY_KEYS, cls_metrics


CLASSES = np.array(["HCC", "ICC", "Metastasis", "HH"])
PROBS = ["p_" + c for c in CLASSES]


def read_oof(path):
    df = pd.read_csv(path, dtype={"patient_id": str}).set_index("patient_id", verify_integrity=True)
    if df.empty or df.index.hasnans or set(df.filter(regex=r"^p_")) != set(PROBS):
        raise ValueError(f"{path}: invalid patient IDs or probability columns")
    prob = df[PROBS].to_numpy(dtype=float)
    if (not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any()
            or not np.allclose(prob.sum(axis=1), 1., rtol=0, atol=1e-6)):
        raise ValueError(f"{path}: invalid probability distribution")
    if not df.true.isin(CLASSES).all() or not np.array_equal(CLASSES[prob.argmax(1)], df.pred):
        raise ValueError(f"{path}: unexpected true class or predictions disagree with argmax")
    return df.sort_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--radar-dir", type=Path, required=True, help="contains portal/ and fourphase/")
    ap.add_argument("--k", type=Path, default=Path("work/portal_finetune_masks/ready/per_patient.csv"))
    ap.add_argument("--out", type=Path, default=Path("work/ensemble_radar_k"))
    args = ap.parse_args()

    radar = read_oof(args.radar_dir / "fourphase/per_patient.csv")
    k = read_oof(args.k)
    portal = read_oof(args.radar_dir / "portal/per_patient.csv")
    for name, other in [("K", k), ("portal", portal)]:
        if not radar[["true", "fold"]].equals(other[["true", "fold"]]):
            raise ValueError(f"{name}: IDs, fold assignments or ground truth differ from fourphase")
    if set(radar.fold) != set(range(5)):
        raise ValueError("Expected five OOF folds (0..4)")

    mixture = (radar[PROBS] + k[PROBS]) * 0.5
    cases = radar[["fold", "true"]].copy()
    cases["pred"] = CLASSES[mixture.to_numpy().argmax(1)]
    cases["radar_pred"] = radar.pred
    cases["k_pred"] = k.pred
    cases = cases.join(mixture)
    y = pd.Categorical(cases.true, categories=CLASSES).codes
    folds = []
    for name, probs in [("K", k[PROBS]), ("portal", portal[PROBS]),
                        ("fourphase", radar[PROBS]), ("ensemble", mixture)]:
        for fold in range(5):
            take = cases.fold == fold
            p = probs.loc[take].to_numpy()
            if len(np.unique(y[take])) != len(CLASSES):
                raise ValueError(f"Fold {fold} is missing a class")
            metrics = cls_metrics(y[take], p.argmax(1), p, len(CLASSES))
            folds.append(dict(model=name, fold=fold, **{key: metrics[key] for key in SUMMARY_KEYS}))

    scores = pd.DataFrame(folds)
    means = scores.groupby("model", sort=False)[list(SUMMARY_KEYS)].mean()
    by_class = []
    for label in CLASSES:
        group = cases[cases.true == label]
        before = group.radar_pred == label
        after = group.pred == label
        by_class.append(dict(diagnosis=label, patients=len(group),
                             changed=int((group.radar_pred != group.pred).sum()),
                             corrected=int((~before & after).sum()), lost=int((before & ~after).sum()),
                             both_wrong_changed=int((~before & ~after & (group.radar_pred != group.pred)).sum())))
    changes = pd.DataFrame(by_class).set_index("diagnosis")
    args.out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(args.out / "per_patient.csv")
    scores.to_csv(args.out / "fold_metrics.csv", index=False)
    means.to_csv(args.out / "summary.csv")
    changes.to_csv(args.out / "changes_by_class.csv")
    print(f"Matched OOF patients: {len(cases)}\n{means.round(4)}")
    for name in ("fourphase", "portal"):
        delta = means.at["ensemble", "macro_f1"] - means.at[name, "macro_f1"]
        print(f"Ensemble minus {name}: macro-F1 {delta:+.4f}")
    print(f"Changed predictions vs fourphase RADAR (grouped by true diagnosis):\n{changes}")


if __name__ == "__main__":
    main()
