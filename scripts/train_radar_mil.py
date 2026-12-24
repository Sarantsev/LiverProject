"""Eight patient-level Expanded2 / multi-lesion comparisons using fixed OOF masks."""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

import train_radar_spatial as spatial
from train_radar_regions import stats, STATS, report

NAMES = ("expanded2", "lesion_stats", "mean_pool", "max_pool", "volume_pool",
         "attention", "gated", "expanded2_mil")
THRESHOLDS = (0., .1, .5, 1.)
FIELDS = ("volume_ml", "sphericity", "elongation", "flatness", "distance_mm", *STATS)


def extract(image, mask):
    """One row per predicted 26-connected component, largest first."""
    ct, lab = nib.load(image), nib.load(mask)
    if len(ct.shape) != 3 or ct.shape != lab.shape or not np.allclose(
            ct.affine, lab.affine, atol=1e-3, rtol=0):
        raise ValueError(f"Portal/mask geometry mismatch: {mask}")
    mat = ct.affine[:3, :3]
    voxel = abs(np.linalg.det(mat))
    if voxel < 1e-8 or ct.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError(f"Expected a nonsingular grid in mm: {image}")
    raw = np.asarray(lab.dataobj)
    if not ((raw == 0) | (raw == 1)).all():
        raise ValueError(f"Nonbinary tumour mask: {mask}")
    if not raw.any():
        return np.empty((0, len(FIELDS)))
    box = ndimage.find_objects(raw.astype(np.uint8), max_label=1)[0]
    labels, count = ndimage.label(raw[box], structure=np.ones((3,)*3, bool))
    boxes = ndimage.find_objects(labels, max_label=count)
    sizes = np.bincount(labels.ravel())[1:]
    volume = np.asarray(ct.dataobj[box], dtype=np.float32)
    faces = [np.linalg.norm(np.cross(mat[:,(i+1)%3], mat[:,(i+2)%3])) for i in range(3)]
    rows = []
    for j in np.argsort(-sizes, kind="stable"):
        crop = boxes[j]
        roi = labels[crop] == j+1
        coords = np.argwhere(roi) @ mat.T
        center = coords.mean(0) + mat @ np.array([s.start for s in crop])
        if not rows:
            origin = center
        coords -= coords.mean(0)
        axes = np.sqrt(np.maximum(np.linalg.eigvalsh(
            coords.T @ coords / len(coords) + mat @ mat.T / 12), 0))
        area = sum(face * np.count_nonzero(np.diff(roi, axis=i, prepend=False, append=False))
                   for i,face in enumerate(faces))
        v = voxel*sizes[j]
        rows.append([v/1000, (36*np.pi*v*v)**(1/3)/area, axes[1]/axes[2], axes[0]/axes[2],
                     np.linalg.norm(center-origin), *stats(volume[crop], roi)])
    if not np.isfinite(rows).all():
        raise ValueError(f"Nonfinite features: {image}")
    return np.asarray(rows)


def filter_bag(bag, threshold):
    # A tiny dominant lesion is still available. Threshold applies to satellites only.
    # NIfTI affines and the determinant can round exact threshold volumes down.
    keep = (bag[:, 0] >= threshold) | np.isclose(bag[:, 0], threshold, rtol=1e-6, atol=0.)
    if len(keep):
        keep[0] = True
    return bag[keep]


def describe(bag):
    v = bag[:,0]
    shares = v/v.sum()
    return np.array([np.log1p(len(v)), np.log1p(v.sum()), np.log1p(v[0]), shares[0],
                     shares[1] if len(v)>1 else 0., np.log1p(v[1:].sum()),
                     -(shares*np.log(shares)).sum(), v.std()/v.mean(),
                     np.log1p(bag[:,4].max()), np.log1p(bag[:,4].mean())])


def instances(bag):
    x = bag.copy()
    x[:,[0,4]] = np.log1p(x[:,[0,4]])
    return x


def pool(bag, name):
    if name == "lesion_stats":
        return describe(bag)
    x = instances(bag)
    if name == "mean_pool":
        return x.mean(0)
    if name == "max_pool":
        return x.max(0)
    if name == "volume_pool":
        return np.average(x, axis=0, weights=bag[:,0])
    raise ValueError(name)


class Attention(nn.Module):
    def __init__(self, gated):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(len(FIELDS), 24), nn.ReLU())
        self.value = nn.Linear(24, 12)
        self.gate = nn.Linear(24, 12) if gated else None
        self.score = nn.Linear(12, 1, bias=False)
        self.output = nn.Linear(24, 4, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, x, mask):
        h = self.features(x)
        z = self.value(h).tanh()
        if self.gate is not None:
            z = z*self.gate(h).sigmoid()
        weights = self.score(z).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(1)
        return self.output((weights.unsqueeze(-1)*h).sum(1)), weights


def attention_fit(name, bags, base, y, a, b, args, seed):
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(np.concatenate([instances(bags[i]) for i in a]))

    def batch(indices):
        samples = [torch.tensor(scaler.transform(instances(bags[i])).clip(-5,5),
                                dtype=torch.float32) for i in indices]
        x = nn.utils.rnn.pad_sequence(samples, batch_first=True)
        mask = torch.arange(x.size(1))[None] < torch.tensor(list(map(len,samples)))[:,None]
        return x.to(args.device), mask.to(args.device)

    x, mask = batch(a)
    model = Attention(name != "attention").to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    offset = torch.tensor(base[a], dtype=torch.float32, device=args.device)
    target = torch.tensor(y[a], dtype=torch.long, device=args.device)
    for _ in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        delta, _ = model(x, mask)
        loss = nn.functional.cross_entropy(offset+delta, target) + .05*delta.square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        delta, weights = model.eval()(*batch(b))
    return delta.cpu().numpy(), weights.cpu().numpy()


def predict(name, bags, bases, y, train, val, args, seed):
    combined = name == "expanded2_mil"
    base = bases[int(combined)]
    good = np.array([len(bag) >= (2 if combined else 1) for bag in bags])
    a = train[good[train]]
    b = val[good[val]]
    scores = base[val].copy()
    attention = {}
    if not len(b) or len(a) < 4 or len(np.unique(y[a])) < 2:
        return softmax(scores, axis=1), attention
    if name in NAMES[1:5]:
        x = np.stack([pool(bags[i], name) for i in a])
        scaler = StandardScaler().fit(x)
        w = spatial.rr.residual(scaler.transform(x).clip(-5,5), base[a], y[a], (.1,))
        delta = scaler.transform(np.stack([pool(bags[i], name) for i in b])).clip(-5,5) @ w
    else:
        delta, weights = attention_fit(name, bags, base, y, a, b, args, seed)
        attention = {int(i): row[:len(bags[i])].tolist() for i,row in zip(b,weights)}
    scores[good[val]] += delta
    return softmax(scores, axis=1), attention


def fold(f, train, val, bags, portal, diff, matrices, settings, y, reference, args):
    if np.intersect1d(train,val).size or np.bincount(y[train], minlength=4).min() < 5:
        raise ValueError("Invalid patient fold")
    def bases(a):
        return spatial.base_logits(portal, diff, matrices, settings, y, a)
    outer = bases(train)
    baseline = softmax(outer[1][val], axis=1)
    np.testing.assert_allclose(baseline, reference, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(baseline.argmax(1), reference.argmax(1))
    variants = {t: [filter_bag(bag,t) for bag in bags] for t in THRESHOLDS}
    grid = {name: {t: [] for t in THRESHOLDS} for name in NAMES[1:]}
    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    for j,(a,b) in enumerate(cv.split(train,y[train])):
        a, b = train[a], train[b]
        inner = bases(a)
        for name in grid:
            for t,filtered in variants.items():
                p,_ = predict(name,filtered,inner,y,a,b,args,args.seed+10*f+j)
                grid[name][t].append(f1_score(y[b],p.argmax(1),average="macro",labels=range(4)))
        print(f"fold {f} inner {j+1}/5", flush=True)
    probs, choices, attention = [reference], {}, {}
    for name, candidates in grid.items():
        means = {t:float(np.mean(scores)) for t,scores in candidates.items()}
        threshold = max(means, key=means.get)
        filtered = variants[threshold]
        p, weights = predict(name,filtered,outer,y,train,val,args,args.seed+10*f+5)
        probs.append(p)
        choices[name] = dict(threshold_ml=threshold, inner_macro_f1=means)
        attention[name] = weights
    return np.stack(probs), choices, attention


def run(args):
    tasks, protocol, ids, classes, folds, y, portal, diff, matrices, settings, ref = spatial.inputs(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not (out/"protocol.json").exists() and any(out.iterdir()):
        raise ValueError("Choose a new output directory")
    protocol.update(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    seed=args.seed, epochs=args.epochs, device=args.device)
    spatial.local.protect(out/"protocol.json",protocol)
    cache = out/"cache"
    cache.mkdir(exist_ok=True)
    bags, rows = [], []
    print(f"MIL: {len(ids)} patients, device={args.device}, epochs={args.epochs}", flush=True)
    for i,(image,mask,_) in enumerate(tasks):
        path = cache/f"{i}.npy"
        if not path.exists():
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp,extract(image,mask),allow_pickle=False)
            tmp.replace(path)
        bag = np.load(path,allow_pickle=False)
        if bag.shape != (int(round(np.expm1(matrices[0][i,1]))) if np.isfinite(matrices[0][i,1]) else 0,
                         len(FIELDS)):
            raise ValueError(f"Component count mismatch for patient index {i}")
        if len(bag):
            np.testing.assert_allclose(np.log1p(bag[:,0].sum()),matrices[0][i,0],atol=1e-6)
        bags.append(bag)
        for k,row in enumerate(bag):
            rows.append(dict(patient_id=ids[i], component=k+1, **dict(zip(FIELDS,row))))
        if (i+1)%20 == 0 or i+1 == len(ids):
            print(f"Radiomics {i+1}/{len(ids)}",flush=True)
    pd.DataFrame(rows).to_csv(out/"components.csv",index=False)
    print("Empty masks:",sum(not len(b) for b in bags), "components:",len(rows), flush=True)
    probs = np.full((len(NAMES),len(ids),4),np.nan)
    tuning, weights, metrics = [], [], []
    for f in range(5):
        train, val = np.flatnonzero(folds!=f), np.flatnonzero(folds==f)
        path = out/f"fold{f}.npz"
        if not path.exists():
            p, choices, attention = fold(f,train,val,bags,portal,diff,matrices,settings[f],
                                         y,ref[val],args)
            if not np.isfinite(p).all() or not np.allclose(p.sum(2),1):
                raise ValueError("Invalid probabilities")
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,p=p,val=val,choices=json.dumps(choices),attention=json.dumps(attention))
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as data:
            np.testing.assert_array_equal(data["val"],val)
            probs[:,val] = data["p"]
            choices = json.loads(data["choices"].item())
            attention = json.loads(data["attention"].item())
        scores = {}
        for name, p in zip(NAMES,probs):
            scores[name] = f1_score(y[val],p[val].argmax(1),average="macro")
            if name == "expanded2":
                continue
            threshold = choices[name]["threshold_ml"]
            for t,score in choices[name]["inner_macro_f1"].items():
                tuning.append(dict(fold=f,model=name,threshold_ml=float(t),inner_macro_f1=score,
                                   selected=float(t)==threshold))
            for identity, values in attention[name].items():
                i = int(identity)
                for k,value in enumerate(values):
                    weights.append(dict(patient_id=ids[i],fold=f,model=name,component=k+1,
                                        threshold_ml=threshold,volume_ml=bags[i][k,0],weight=value))
        metrics.append(dict(fold=f,**scores))
        print(f"Fold {f}",{k:round(v,4) for k,v in scores.items()},flush=True)
    pd.DataFrame(tuning).to_csv(out/"thresholds.csv",index=False)
    pd.DataFrame(weights).to_csv(out/"attention_weights.csv",index=False)
    pd.DataFrame(metrics).to_csv(out/"fold_f1.csv",index=False)
    report(out,ids,classes,y,NAMES,probs,folds)
    groups = []
    count = np.array(list(map(len,bags)))
    for name,p in zip(NAMES,probs):
        for c,diagnosis in enumerate(classes):
            for group,selected in (("0",count==0),("1",count==1),("2-3",(count>=2)&(count<=3)),("4+",count>=4)):
                idx = selected & (y==c)
                if idx.any():
                    calls = p[idx].argmax(1)
                    groups.append(dict(model=name,diagnosis=diagnosis,components=group,n=int(idx.sum()),
                                       recall=float((calls==c).mean()),
                                       **{"pred_"+label:int((calls==j).sum()) for j,label in enumerate(classes)}))
    pd.DataFrame(groups).to_csv(out/"subgroups.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=Path("configs/default.yaml"))
    parser.add_argument("--out",type=Path)
    parser.add_argument("--epochs",type=int,default=60)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Expected positive --epochs")
    args.work = args.work.resolve()
    args.out = (args.out or args.work/"mil_screen").resolve()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
