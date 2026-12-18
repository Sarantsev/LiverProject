"""Evaluate automatic liver and OOF lesion masks with portal and delayed CT."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage


def reference_region(lesion, liver, spacing):
    """Largest lesion and 2–10 mm outer shell within the liver, excluding all lesions."""
    labels, count = ndimage.label(lesion, structure=np.ones((3, 3, 3), bool))
    if not count:
        return None
    main = np.bincount(labels.ravel())[1:].argmax() + 1
    box = ndimage.find_objects((labels == main).astype(np.uint8), max_label=1)[0]
    pad = np.ceil(10 / np.asarray(spacing)).astype(int)
    crop = tuple(slice(max(0, s.start-p), min(n, s.stop+p))
                 for s, p, n in zip(box, pad, labels.shape))
    core = labels[crop] == main
    distance = ndimage.distance_transform_edt(~core, sampling=spacing)
    shell = liver[crop] & ~lesion[crop] & (distance > 2) & (distance <= 10)
    return crop, core, shell


def measure(image, core, shell):
    background = float(np.median(image[shell]))
    return background, float(np.median(image[core])) - background


def mask_on_portal(obj, ct, *, resample=False):
    """Map portal voxel centres into source-mask coordinates using NIfTI affines."""
    if len(obj.shape) != 3 or len(ct.shape) != 3:
        raise ValueError("Expected 3D portal CT and mask")
    arr = np.asarray(obj.dataobj)
    if not np.isin(arr, [0, 1]).all():
        raise ValueError(f"Expected binary mask: {obj.get_filename()}")
    arr = arr.astype(bool)
    if obj.shape == ct.shape and np.allclose(obj.affine, ct.affine, atol=1e-3, rtol=0):
        return arr, False
    if not resample:
        raise ValueError(f"Tumor mask/portal geometry mismatch: {obj.get_filename()}")
    if any(im.header.get_xyzt_units()[0] not in ("mm", "unknown") for im in (ct, obj)):
        raise ValueError("Expected millimetre coordinates")
    transform = np.linalg.solve(obj.affine, ct.affine)
    mapped = ndimage.affine_transform(arr, transform[:3, :3], offset=transform[:3, 3],
                                      output_shape=ct.shape, order=0, cval=False, prefilter=False)
    return mapped, True


def extract(image, mask, liver, delayed):
    import nibabel as nib
    import SimpleITK as sitk
    from train_radar_regions import align

    row = dict(background=None, contrast=None, change=None, status="empty")
    ct = nib.load(image)
    lesion, _ = mask_on_portal(nib.load(mask), ct)
    organ, changed = mask_on_portal(nib.load(liver), ct, resample=True)
    row["liver_resampled"] = changed
    if not organ.any():
        row["status"] = "empty_liver_on_portal"
        return row
    roi = reference_region(lesion, organ, nib.affines.voxel_sizes(ct.affine))
    if roi is None:
        return row
    crop, core, shell = roi
    row.update(core_voxels=int(core.sum()), shell_voxels=int(shell.sum()))
    if shell.sum() < 20:
        row.update(status="small_reference")
        return row
    portal = np.asarray(ct.dataobj[crop], dtype=np.float32)
    if not np.isfinite(portal[core | shell]).all():
        raise ValueError(f"Invalid portal HU: {image}")
    row["background"], row["contrast"] = measure(portal, core, shell)
    try:
        fixed = sitk.ReadImage(str(image), sitk.sitkFloat32)
        aligned = align(fixed, delayed, crop, core | shell, row, "delayed")
    except (ValueError, RuntimeError) as exc:
        row.update(status="registration_failed", reason=str(exc))
        return row
    row.update(status="ok", change=measure(aligned, core, shell)[1] - row["contrast"])
    return row


def run(args):
    import pandas as pd
    import SimpleITK as sitk
    from train_radar_ap_texture import compare_groups
    from train_radar_spatial import inputs, local, regions

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    tasks, protocol, ids, classes, folds, y, portal, diff, matrices, settings, ref = inputs(args)
    cache = args.out/"cache"
    sources = []
    signatures = []
    for image, mask, _ in tasks:
        liver = image.with_name("liver_mask.nii.gz")
        delayed = image.with_name("delayed.nii.gz")
        if not liver.exists():
            raise FileNotFoundError(f"Missing automatic organ mask: {liver}. Extract liver_mask_pvp.nii.gz from the patient archive.")
        sources.append((image, mask, liver, delayed))
        signatures.append([[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in (liver, delayed)])
    protocol.update(context_inputs=signatures, code=hashlib.sha256(
        Path(__file__).read_bytes()+Path(compare_groups.__code__.co_filename).read_bytes()).hexdigest())
    cache.mkdir(parents=True, exist_ok=True)
    local.protect(args.out/"protocol.json", protocol)
    rows = []
    for index, source in enumerate(sources):
        dest = cache/f"{index}.json"
        if not dest.exists():
            result = extract(*source)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False))
            tmp.replace(dest)
        rows.append(json.loads(dest.read_text()))
        if (index+1) % 20 == 0:
            print(f"Processed {index+1}/{len(ids)}", flush=True)
    frame = pd.DataFrame(rows, index=ids)
    frame.to_csv(args.out/"features_qc.csv", index_label="patient_id")
    print(frame.status.value_counts().to_dict(), flush=True)
    columns = ["background", "contrast"]
    groups = [frame[cols].to_numpy(float) for cols in (columns, columns+["change"])]
    names = ["expanded2", "portal_liver", "portal_delayed_liver"]
    probs = compare_groups(args.out, ids, classes, folds, y, portal, diff, matrices, settings,
                           ref, groups, names)
    extra = args.out/"delayed_vs_portal"
    extra.mkdir(exist_ok=True)
    regions.report(extra, ids, classes, y, names[1:], probs[1:], folds)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.out = args.work/"liver_context_v2"
    with threadpool_limits(limits=1):
        run(args)
