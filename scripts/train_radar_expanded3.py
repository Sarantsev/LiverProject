"""Four-phase liver-relative enhancement and tumour heterogeneity on Expanded2 folds."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import nibabel as nib
import numpy as np
from scipy import ndimage

import train_radar_liver_context as context

PHASES = ("non_contrast", "arterial", "portal", "delayed")
PAIRS = ((0, 1), (1, 2), (2, 3))
DYNAMIC = ["contrast_"+p for p in PHASES] + ["change_"+PHASES[j] for _, j in PAIRS]
SPATIAL = ["rim_minus_center_"+p for p in PHASES] + ["rim_change_"+PHASES[j] for _, j in PAIRS]


def describe(images, lesion, reference, spacing):
    # Use physical distance from the inner border, including at image edges.
    distance = ndimage.distance_transform_edt(np.pad(lesion, 1), sampling=spacing)[1:-1,1:-1,1:-1]
    center = lesion & (distance > 2 + 1e-6)
    rim = lesion & ~center
    split = min(center.sum(), rim.sum()) >= 10
    row = dict(center_voxels=int(center.sum()), rim_voxels=int(rim.sum()), split=bool(split))
    contrasts, gradients = [], []
    for phase in PHASES:
        image = images[phase]
        if not np.isfinite(image[lesion | reference]).all():
            raise ValueError("Invalid CT values in ROI")
        bg, contrast = context.measure(image, lesion, reference)
        row["reference_"+phase] = bg
        contrasts.append(contrast)
        if split:
            gradients.append(float(np.median(image[rim])) - float(np.median(image[center])))
    for keys, values in [(DYNAMIC, contrasts), (SPATIAL, gradients)]:
        if values:
            row.update(zip(keys, values + [values[j]-values[i] for i,j in PAIRS]))
    return row


def extract(paths, mask, liver):
    import SimpleITK as sitk
    from train_radar_regions import align
    ct = nib.load(paths["portal"])
    lesion, _ = context.mask_on_portal(nib.load(mask), ct)
    spacing = nib.affines.voxel_sizes(ct.affine)
    organ, changed = context.mask_on_portal(nib.load(liver), ct, resample=True)
    row = dict(liver_resampled=changed, status="empty")
    roi = context.reference_region(lesion, organ, spacing)
    if roi is None:
        return row
    crop, main, reference = roi
    row["reference_voxels"] = int(reference.sum())
    if reference.sum() < 20:
        return dict(row, status="small_reference")
    images = {"portal": np.asarray(ct.dataobj[crop], dtype=np.float32)}
    fixed = sitk.ReadImage(str(paths["portal"]), sitk.sitkFloat32)
    for phase in PHASES:
        if phase == "portal":
            continue
        try:
            images[phase] = align(fixed, paths[phase], crop, main | reference, row, phase)
        except (ValueError, RuntimeError) as exc:
            return dict(row, status="registration_failed", phase=phase, reason=str(exc))
    row.update(describe(images, main, reference, spacing))
    row["status"] = "ok" if row["split"] else "small_center_or_rim"
    return row


def automatic_liver(executable, image, target):
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            subprocess.run([str(executable), "-i", str(image), "-o", tmp,
                            "--roi_subset", "liver"], check=True)
            (Path(tmp)/"liver.nii.gz").replace(target)
    return target


def run(args):
    import pandas as pd
    import SimpleITK as sitk
    import train_radar_ap_texture as texture
    from train_radar_spatial import inputs, local, regions
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    tasks, protocol, ids, classes, folds, y, portal, diff, matrices, settings, ref = inputs(args)
    cache = args.out/"cache"
    cache.mkdir(parents=True, exist_ok=True)
    def stamp(p):
        return [str(p), p.stat().st_size, p.stat().st_mtime_ns]
    sources = []
    for image, mask, _ in tasks:
        paths = {p: image.with_name(p+".nii.gz") for p in PHASES}
        paths["portal"] = image
        liver = image.with_name("liver_mask.nii.gz") if args.archive else None
        sources.append((paths, mask, liver))
    signature = [[stamp(p) for p in [*paths.values(), mask, liver] if p is not None]
                 for paths, mask, liver in sources]
    code = hashlib.sha256()
    for name in (__file__, context.__file__, regions.__file__, texture.__file__):
        code.update(Path(name).read_bytes())
    protocol.update(inputs_v3=signature, code=code.hexdigest(),
                    liver="archive" if args.archive else stamp(args.totalseg))
    local.protect(args.out/"protocol.json", protocol)
    print(f"Expanded3, {len(ids)} patients, liver={protocol['liver']}", flush=True)
    rows = []
    for i, (paths, mask, liver) in enumerate(sources):
        dest = cache/f"{i}.json"
        if not dest.exists():
            if liver is None:
                liver = automatic_liver(args.totalseg, paths["portal"], cache/f"{i}.nii.gz")
            result = extract(paths, mask, liver)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False))
            tmp.replace(dest)
        rows.append(json.loads(dest.read_text()))
        if i % 10 == 0 or i+1 == len(ids):
            print(f"[{i+1}/{len(ids)}] {rows[-1]['status']}", flush=True)
    frame = pd.DataFrame(rows, index=ids)
    frame.to_csv(args.out/"features_qc.csv", index_label="patient_id")
    print(frame.status.value_counts().to_dict(), flush=True)
    groups = [frame.reindex(columns=cols).to_numpy(float)
              for cols in (DYNAMIC, DYNAMIC+SPATIAL)]
    names = ["expanded2", "dynamics", "expanded3"]
    probs = texture.compare_groups(args.out, ids, classes, folds, y, portal, diff, matrices,
                                   settings, ref, groups, names)
    extra = args.out/"vs_dynamics"
    extra.mkdir(exist_ok=True)
    regions.report(extra, ids, classes, y, names[1:], probs[1:], folds)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", action="store_true", help="Use existing liver_mask.nii.gz")
    source.add_argument("--totalseg", type=Path, help="Path to TotalSegmentator executable")
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.out = args.work/("expanded3_archive" if args.archive else "expanded3_auto")
    with threadpool_limits(limits=1):
        run(args)
