"""Train paired static and patient-gated residual phase heads on frozen RADAR features."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml

from radar_probe import PHASES, MERGE, cache_path, inputs
from liver_sppvr.train.metrics import cls_metrics, write_summary
from liver_sppvr.train.splits import labels_from_manifest, make_kfold_splits, merged_class_names

EXTRA = ("non_contrast", "arterial", "delayed")


class PhaseCorrection(nn.Module):
    def __init__(self, gated):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(3, 256, 4))
        self.gate = nn.Sequential(nn.Linear(256, 16), nn.Tanh(), nn.Linear(16, 3)) if gated else None
        if gated:
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, base_logits, portal, differences):
        importance = (self.gate(portal).softmax(-1) * 3 if self.gate is not None
                      else torch.ones_like(differences[:, :, 0]))
        correction = torch.einsum("bpd,pdc->bpc", differences, self.weights)
        return base_logits + (importance.unsqueeze(-1) * correction).sum(1), importance


def run(work, config):
    cfg = yaml.safe_load(config.read_text())
    names = cfg["classifier"]["class_names"]
    classes = merged_class_names(names, MERGE)
    seed = cfg["project"]["seed"]
    man = pd.read_csv(cfg["data"]["manifest"], dtype={"patient_id": str})
    paths = inputs(man, names)
    labels = labels_from_manifest(man, names)
    folds = make_kfold_splits(labels, k=5, seed=seed)
    base = work / "head_ablation/portal/direct4"
    saved = json.loads((base / "splits.json").read_text())
    expected = [dict(fold=i, train=sorted(tr), val=sorted(va)) for i, (tr, va) in enumerate(folds)]
    if saved != expected:
        raise ValueError("Portal direct4 splits differ from the current experiment")
    old = pd.read_csv(base / "per_patient.csv", dtype={"patient_id": str}).set_index("patient_id", verify_integrity=True)
    if set(old.index) != set(paths.index):
        raise ValueError("Different patient cohort in portal direct4")
    features = {}
    for phase in PHASES:
        x = np.stack([np.load(cache_path(work, pid, phase, Path(p).resolve())) for pid, p in paths[phase].items()])
        if x.shape != (len(paths), 256) or not np.isfinite(x).all():
            raise ValueError(f"Invalid feature cache: {phase}")
        features[phase] = x
    portal = features["portal"]
    diff = torch.from_numpy(np.stack([features[p] - portal for p in EXTRA], axis=1)).float()
    y = torch.tensor([classes.index(MERGE.get(names[labels[p]], names[labels[p]])) for p in paths.index])
    columns = ["p_" + c for c in classes]
    for gated, name in [(False, "static"), (True, "gated")]:
        out = work / "phase_correction" / name
        out.mkdir(parents=True, exist_ok=True)
        rows, scores = [], []
        for i, (train, val) in enumerate(folds):
            tr, va = paths.index.get_indexer(train), paths.index.get_indexer(val)
            ckpt = joblib.load(base / f"fold{i}.joblib")
            model = ckpt["model"]
            if ckpt["original_classes"] != classes or list(model.classes_) != list(range(4)):
                raise ValueError("Expected a direct four-class portal head")
            base_logits = torch.tensor(model.decision_function(portal), dtype=torch.float32)
            reference = old.loc[val]
            if not (reference.fold.eq(i).all() and np.array_equal(reference.true, np.asarray(classes)[y[va].numpy()])
                    and np.allclose(base_logits[va].softmax(1).numpy(), reference[columns], atol=1e-5)):
                raise ValueError(f"Cannot reproduce portal predictions for fold {i}")
            portal_z = torch.as_tensor(model[0].transform(portal), dtype=torch.float32)
            mu = diff[tr].mean(0)
            sd = diff[tr].std(0, unbiased=False).clamp_min(1e-6)
            dz = (diff - mu) / sd

            torch.manual_seed(seed + i)
            rng = torch.Generator().manual_seed(seed + i)
            head = PhaseCorrection(gated)
            optimizer = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.01)
            for _ in range(30):
                for idx in torch.tensor(tr)[torch.randperm(len(tr), generator=rng)].split(32):
                    logits, _ = head(base_logits[idx], portal_z[idx], dz[idx])
                    loss = nn.functional.cross_entropy(logits, y[idx])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            with torch.no_grad():
                logits, weights = head(base_logits[va], portal_z[va], dz[va])
                probs = logits.softmax(1).numpy()
            pred = probs.argmax(1)
            metric = cls_metrics(y[va].numpy(), pred, probs, len(classes))
            scores.append(dict(fold=i, **metric))
            for j, pid in enumerate(val):
                rows.append(dict(patient_id=pid, fold=i, true=classes[y[va[j]]], pred=classes[pred[j]],
                                 **dict(zip(columns, probs[j])), **dict(zip(["weight_"+p for p in EXTRA], weights[j].tolist()))))
            torch.save(dict(state=head.state_dict(), mean=mu, std=sd, phases=EXTRA, classes=classes,
                            gated=gated, portal_head=str(base / f"fold{i}.joblib")), out / f"fold{i}.pth")
            print(f"{name} fold {i}: macro-F1 {metric['macro_f1']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out / "per_patient.csv", index=False)
        write_summary(scores, str(out), f"RADAR {name} phase correction", 5, classes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()
    run(args.work.resolve(), args.config)
