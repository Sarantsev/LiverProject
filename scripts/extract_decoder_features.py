"""Pool the final decoder features inside predicted lesions on the nnU-Net grid."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch


@torch.inference_mode()
def pool_case(network, data, seg, patch, device):
    # Partition the foreground bounding box into disjoint cores. Center a full
    # training-size patch on each core for context, averaging each voxel once.
    mask = seg[0] > 0
    coords = np.nonzero(mask)
    layer = network.decoder.seg_layers[-1]
    if not coords[0].size:
        return np.zeros(layer.in_channels, np.float32)
    axes = []
    for coord, width in zip(coords, patch):
        lo, hi = int(coord.min()), int(coord.max()) + 1
        axes.append([(a, min(a + width, hi)) for a in range(lo, hi, width)])

    sums = torch.zeros(layer.in_channels, device=device)
    count = 0
    captured = []
    hook = layer.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0]))
    try:
        for core in itertools.product(*axes):
            region = tuple(slice(a, b) for a, b in core)
            selected = mask[region]
            if not selected.any():
                continue
            start = [max(0, min((a+b-w)//2, n-w)) for (a,b), w, n
                     in zip(core, patch, mask.shape)]
            window = tuple(slice(s, s+w) for s, w in zip(start, patch))
            block = data[(slice(None), *window)]
            pad = [(0, 0)] + [(0, w-n) for w, n in zip(patch, block.shape[1:])]
            x = torch.from_numpy(np.pad(block, pad)).unsqueeze(0).to(device)
            captured.clear()
            network(x)
            local = tuple(slice(a-s, b-s) for (a,b), s in zip(core, start))
            features = captured.pop()[0][(slice(None), *local)]
            sums += features[:, torch.from_numpy(selected).to(device)].float().sum(1)
            count += int(selected.sum())
    finally:
        hook.remove()
    return (sums / count).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True, help="nnU-Net splits_final.json")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pred-masks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fold", type=int, required=True)
    args = ap.parse_args()
    os.environ["nnUNet_compile"] = "false"
    import nibabel as nib
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    with (args.raw / "pid_map.csv").open() as f:
        patients = {r["case_id"]: r["patient_id"] for r in csv.DictReader(f)}
    with args.pred_masks.open() as f:
        masks = {r["patient_id"]: r for r in csv.DictReader(f)}
    split = json.loads(args.splits.read_text())[args.fold]
    val = {patients[c] for c in split["val"]}
    if (set(patients.values()) != set(masks) or set(split["train"]) & set(split["val"])
            or set(split["train"] + split["val"]) != set(patients)
            or val != {pid for pid, r in masks.items() if int(r["fold"]) == args.fold}):
        raise ValueError("Incompatible mask cohort or fold assignments")
    predictor = nnUNetPredictor(device=torch.device("cuda"))
    predictor.initialize_from_trained_model_folder(str(args.model_dir), (args.fold,), "checkpoint_final.pth")
    net = predictor.network.eval().to(predictor.device)
    net.load_state_dict(predictor.list_of_parameters[0])
    config = predictor.configuration_manager
    prep = config.preprocessor_class(verbose=False)
    ids, vectors = [], []
    for case, pid in sorted(patients.items()):
        images = sorted((args.raw / "imagesTr").glob(f"{case}_????.nii.gz"))
        if len(images) != len(predictor.dataset_json["channel_names"]):
            raise ValueError(f"{case}: missing CT channel")
        mask_path = masks[pid]["pred_mask_path"]
        ref, pred = nib.load(images[0]), nib.load(mask_path)
        if ref.shape != pred.shape or not np.allclose(ref.affine, pred.affine, atol=1e-3):
            raise ValueError(f"{pid}: predicted mask and CT grids differ")
        data, seg, _ = prep.run_case(list(map(str, images)), mask_path,
                                     predictor.plans_manager, config, predictor.dataset_json)
        vectors.append(pool_case(net, data, seg, config.patch_size, predictor.device))
        ids.append(pid)
        if len(ids) % 20 == 0:
            print(f"fold {args.fold}: {len(ids)}/{len(patients)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"fold{args.fold}.npz"
    with tempfile.NamedTemporaryFile(dir=args.out, delete=False) as tmp:
        np.savez(tmp, patient_ids=ids, features=np.stack(vectors), fold=args.fold,
                 val_ids=sorted(val), mask_sha=hashlib.sha256(args.pred_masks.read_bytes()).hexdigest())
    os.replace(tmp.name, dest)
    print(dest, flush=True)


if __name__ == "__main__":
    main()
