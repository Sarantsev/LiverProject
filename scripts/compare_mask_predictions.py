"""Compare predictions on the same patients before and after changing binary masks."""
import argparse
import csv
from statistics import mean


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    patients = {r["patient_id"]: r for r in rows}
    if not patients or len(patients) != len(rows):
        raise ValueError(f"Empty or duplicate patient IDs in {path}")
    return patients


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("ready", "finetuned", "out"):
        ap.add_argument(arg)
    args = ap.parse_args()
    a, b = read(args.ready), read(args.finetuned)
    if a.keys() != b.keys():
        raise ValueError("Different patient cohorts")
    rows = []
    for pid, old in a.items():
        new = b[pid]
        if old["true"] != new["true"] or old["fold"] != new["fold"]:
            raise ValueError(f"Different labels or folds for {pid}")
        truth = old["true"]
        delta = float(new[f"p_{truth}"]) - float(old[f"p_{truth}"])
        rows.append(dict(patient_id=pid, fold=old["fold"], true=truth,
                         ready=old["pred"], finetuned=new["pred"], delta_p_true=delta,
                         dice_ready=old["dice"], dice_finetuned=new["dice"]))
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    changed = [r for r in rows if r["ready"] != r["finetuned"]]
    print(f"Changed class: {len(changed)}/{len(rows)} ({len(changed)/len(rows):.1%})")
    print("Corrected:", sum(r["finetuned"] == r["true"] for r in changed))
    print("Became incorrect:", sum(r["ready"] == r["true"] for r in changed))
    print("Mean absolute change in P(true class):", round(mean(abs(r["delta_p_true"]) for r in rows), 4))


if __name__ == "__main__":
    main()
