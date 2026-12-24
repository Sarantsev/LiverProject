"""Descriptive patient-level error analysis of Expanded2 and aligned OOF classifiers."""

import argparse
import hashlib
import json
import os
import re
import tarfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage

CLASSES = ["HCC", "ICC", "Metastasis", "HH"]
PROBS = ["p_" + c for c in CLASSES]
META = {
    "center": (
        "center",
        "centre",
        "site",
        "hospital",
        "centerid",
        "siteid",
        "hospitalid",
        "institutionname",
        "institution",
        "medicalcenter",
        "hospitalname",
    ),
    "scanner": ("scanner", "scannermodel", "manufacturermodelname", "ctmodel"),
    "manufacturer": ("manufacturer", "vendor"),
    "protocol": ("protocol", "protocolname", "scanprotocol"),
    "kernel": ("kernel", "convolutionkernel", "reconstructionkernel"),
    "kvp": ("kvp", "tubevoltage"),
    "thickness_mm": ("slicethickness", "slicethicknessmm", "thicknessmm"),
}


def read_oof(path, ref=None):
    df = pd.read_csv(path, dtype={"patient_id": str})
    if "fold" not in df and (path.parent / "oof.csv").exists():
        df = pd.read_csv(path.parent / "oof.csv", dtype={"patient_id": str})
    if not {"patient_id", "fold", "pred", "true"}.issubset(df.columns):
        raise ValueError("missing patient_id, fold, true or pred")
    if df.patient_id.isna().any() or df.patient_id.duplicated().any():
        raise ValueError("missing or repeated IDs")
    df = df.set_index("patient_id")
    if set(df.fold) != set(range(5)) or not df[["true", "pred"]].isin(CLASSES).all().all():
        raise ValueError("incompatible labels or folds")
    if ref is not None:
        if set(ref.index) != set(df.index):
            raise ValueError("different patient set")
        df = df.loc[ref.index]
        if not (df.fold == ref.fold).all() or not (df.true == ref.true).all():
            raise ValueError("different truth or fold assignment")
    if ref is None or set(PROBS).issubset(df.columns):
        p = df[PROBS].to_numpy(float)
        if (
            not np.isfinite(p).all()
            or (p < 0).any()
            or (p > 1).any()
            or not np.allclose(p.sum(1), 1, atol=1e-5)
        ):
            raise ValueError("invalid probabilities")
        if ref is None and not np.array_equal(np.array(CLASSES)[p.argmax(1)], df.pred):
            raise ValueError("Expanded2 probability/decision mismatch")
    return df


def models(work, out, ref, extra):
    # Explicit pred is authoritative for cost-sensitive decisions.
    predictions = {"expanded2": ref.pred}
    inventory = []
    paths = set(work.glob("*/per_patient.csv")) | set(work.glob("*/*/per_patient.csv"))
    paths.update(work.glob("*/*/*/per_patient.csv"))
    for path in sorted(paths | set(extra)):
        if out in path.parents or path == work / "regions_multi/expanded2/per_patient.csv":
            continue
        name = str(path.parent.relative_to(work)) if work in path.parents else str(path.parent)
        reason = "included"
        if re.search(r"(^|[/_])(oracle|random|gt|manual)([/_]|$)", name.lower()):
            reason = "excluded control or label-aware method"
        elif path.parent.parent.name.startswith("vs_"):
            reason = "duplicate report"
        else:
            try:
                frame = read_oof(path, ref)
                if path.parent.name == "expanded2" and frame.pred.equals(ref.pred):
                    reason = "duplicate Expanded2"
                else:
                    predictions[name] = frame.pred
            except (ValueError, KeyError, OSError) as exc:
                if path in extra:
                    raise
                reason = str(exc)
        inventory.append({"model": name, "status": reason})
    pd.DataFrame(inventory, columns=["model", "status"]).to_csv(out / "model_inventory.csv", index=False)
    return pd.DataFrame(predictions)


def components(mask, voxel_ml):
    labels, n = ndimage.label(mask, np.ones((3, 3, 3), bool))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:] * voxel_ml
    return labels, {
        "components": n,
        "volume_ml": float(sizes.sum()),
        "largest_ml": float(sizes.max(initial=0)),
        "components_01ml": int((sizes >= 0.1 - 1e-8).sum()),
    }


def measure(image, expert, prediction):
    ct, gt, pr = map(nib.load, (image, expert, prediction))
    for obj in (ct, gt, pr):
        if (
            len(obj.shape) != 3
            or obj.shape != ct.shape
            or not np.allclose(obj.affine, ct.affine, atol=1e-3, rtol=0)
            or obj.header.get_xyzt_units()[0] not in ("mm", "unknown")
        ):
            raise ValueError(f"Check portal mask geometry: {obj.get_filename()}")
    sx, sy, sz = nib.affines.voxel_sizes(ct.affine)
    voxel = abs(np.linalg.det(ct.affine[:3, :3])) / 1000
    if not np.isfinite(voxel) or voxel <= 0:
        raise ValueError(f"Invalid affine: {image}")
    a, b = np.asarray(gt.dataobj), np.asarray(pr.dataobj)
    if not np.isfinite(a).all() or (a < 0).any() or not ((b == 0) | (b == 1)).all():
        raise ValueError(f"Invalid mask labels for {image}")
    a, b = a > 0, b > 0
    box = ndimage.find_objects((a | b).astype(np.uint8), max_label=1)[0]
    if box is None:
        box = (slice(0, 1),) * 3
    a, b = a[box], b[box]
    ga, g = components(a, voxel)
    pb, p = components(b, voxel)
    overlap = a & b
    denom = int(a.sum() + b.sum())
    # Count distinct overlaps, not a forced one-to-one matching.
    pairs = np.unique(ga[overlap].astype(np.int64) * (p["components"] + 1) + pb[overlap])
    gi, pi = np.divmod(pairs, p["components"] + 1)
    hits_g, hits_p = np.bincount(gi), np.bincount(pi)
    return dict(
        dice=float(2 * overlap.sum() / denom) if denom else None,
        spacing_x_mm=float(sx),
        spacing_y_mm=float(sy),
        spacing_z_mm=float(sz),
        slices=int(ct.shape[2]),
        component_delta=p["components"] - g["components"],
        missed_gt=int(g["components"] - np.count_nonzero(hits_g)),
        unmatched_pred=int(p["components"] - np.count_nonzero(hits_p)),
        split_gt=int((hits_g > 1).sum()),
        merged_pred=int((hits_p > 1).sum()),
        **{"gt_" + k: v for k, v in g.items()},
        **{"pred_" + k: v for k, v in p.items()},
    )


def metadata(table, ids):
    lookup = {re.sub("[^a-z0-9]", "", c.lower()): c for c in table.columns}
    key = next((lookup[k] for k in ("patientid", "id", "caseid") if k in lookup), None)
    if not key:
        raise ValueError("Metadata needs patient_id or ID")
    bare = {pid.split(":")[-1]: pid for pid in ids}
    if len(bare) != len(ids):
        raise ValueError("Ambiguous bare IDs")
    table = table.copy()
    table.index = [bare.get(v, v) for v in table[key].astype(str).str.strip()]
    table = table.loc[table.index.isin(ids)]
    if not len(table) or not table.index.is_unique:
        raise ValueError("Metadata IDs unmatched or duplicated")
    result = pd.DataFrame(index=ids)
    for field, aliases in META.items():
        col = next((lookup[k] for k in aliases if k in lookup), None)
        if col:
            result[field] = table[col].astype("string").str.strip().replace("", pd.NA)
    return result


def dicom_header(archive):
    """Optional first clearly labelled portal DICOM. Do not extract files or infer sites from IDs."""
    import pydicom

    tags = [
        "InstitutionName",
        "ManufacturerModelName",
        "Manufacturer",
        "ProtocolName",
        "ConvolutionKernel",
        "KVP",
        "SliceThickness",
    ]
    if not archive.is_file():
        return {}
    with tarfile.open(archive, "r") as tar:
        for entry in tar:
            if not entry.isfile() or not re.search(
                r"(^|[/_ .-])(pvp|portal|portalvenous)([/_ .-]|$)", entry.name, re.IGNORECASE
            ):
                continue
            if entry.name.lower().endswith((".gz", ".nii", ".json", ".txt", ".csv")):
                continue
            try:
                with tar.extractfile(entry) as f:
                    ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=tags)
            except pydicom.errors.InvalidDicomError:
                continue
            result = {}
            for k, t in zip(META, tags):
                value = ds.get(t)
                if value is not None and str(value).strip():
                    result[k] = (
                        format(float(value), "g") if k in ("kvp", "thickness_mm") else str(value).strip()
                    )
            if result:
                return result
    return {}


def stamp(path):
    return [str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns]


def collect(args, ref):
    work, out = args.work, args.out
    spec = json.loads((work / "local_screen/protocol.json").read_text())
    ids = spec["patients"]
    if (
        spec["mode"] != "screen"
        or spec["classes"] != CLASSES
        or len(ids) != len(set(ids))
        or set(ids) != set(ref.index)
        or len(spec["masks"]) != len(ids)
    ):
        raise ValueError("Different Expanded2 cohort or segmentation protocol")
    manifest = yaml.safe_load(args.config.read_text())["data"]["manifest"]
    man = pd.read_csv(manifest, dtype=str)
    portal = man.loc[man.phase == "portal"].set_index("patient_id")
    if not portal.index.is_unique:
        raise ValueError("Duplicate portal scans")
    portal = portal.loc[ids]
    truth = portal.tumor_type.replace({"CRLM": "Metastasis", "BCLM": "Metastasis"})
    if not (truth == ref.loc[ids, "true"]).all():
        raise ValueError("Manifest diagnoses differ from Expanded2")
    meta = metadata(portal.reset_index(), ids)
    sources = [Path("data/big/meta_info_patient.csv")] if not args.meta else args.meta
    for path in sources:
        if not args.meta and not path.exists():
            continue
        extra = metadata(pd.read_csv(path, dtype=str), ids)
        meta = extra.combine_first(meta)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []
    for i, pid in enumerate(ids):
        image, gt = Path(portal.at[pid, "image_path"]), Path(portal.at[pid, "mask_path"])
        path, size, mtime = spec["masks"][i]
        pred = Path(path)
        fold = int(ref.at[pid, "fold"])
        if (
            pred.name != re.sub(r"[^A-Za-z0-9_-]+", "_", pid) + ".nii.gz"
            or pred.name[:-7] not in spec["splits"][fold]["val"]
            or pred.samefile(gt)
            or stamp(pred)[1:] != [size, mtime]
        ):
            raise ValueError(f"Changed or incorrect OOF mask: {pid}")
        signature = [version, pid, stamp(image), stamp(gt), stamp(pred)]
        if args.dicom_dir:
            archive = args.dicom_dir / (pid.split(":")[-1] + ".tar")
            signature.append(stamp(archive) if archive.exists() else "absent")
        dest = cache / f"{i}.json"
        saved = json.loads(dest.read_text()) if dest.exists() else {}
        if saved.get("signature") != signature:
            row = measure(image, gt, pred)
            if args.dicom_dir:
                row.update(dicom_header(archive))
            saved = {"signature": signature, "row": row}
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(saved, allow_nan=False))
            tmp.replace(dest)
        rows.append(saved["row"])
        if (i + 1) % 20 == 0 or i + 1 == len(ids):
            print(f"Masks {i + 1}/{len(ids)}", flush=True)
    result = meta.combine_first(pd.DataFrame(rows, index=ids))
    for key in META:
        if key not in result:
            result[key] = pd.NA
        print(f"{key}: {result[key].notna().sum()}/{len(ids)} available")
    return result


def grouped(df, field):
    rows = []
    for value, part in df.groupby(field, dropna=False, observed=True):
        for label in ["ALL", *CLASSES]:
            x = part if label == "ALL" else part[part.true == label]
            if not len(x):
                continue
            rows.append(
                dict(
                    group=value,
                    diagnosis=label,
                    n=len(x),
                    errors=int(x.error.sum()),
                    correct_rate=1 - x.error.mean(),
                    median_dice=x.dice.median(),
                    median_gt_ml=x.gt_volume_ml.median(),
                    high_conf_errors=int(x.high_error.sum()),
                    **{"called_" + c: int((x.pred == c).sum()) for c in CLASSES},
                )
            )
    return pd.DataFrame(rows)


def report(df, predictions, out, threshold):
    df = df.copy()
    df.index.name = "patient_id"
    df["dice"] = pd.to_numeric(df.dice)
    df["error"] = df.pred != df.true
    df["confidence"] = df[PROBS].max(axis=1)
    df["true_probability"] = [df.at[i, "p_" + label] for i, label in df.true.items()]
    df["margin"] = df.confidence - np.sort(df[PROBS].to_numpy(), axis=1)[:, -2]
    df["high_error"] = df.error & (df.confidence >= threshold)
    wrong = predictions.ne(df.true, axis=0)
    df["models_wrong"] = wrong.sum(axis=1)
    df["models_total"] = len(predictions.columns)
    df["all_wrong"] = wrong.all(axis=1) if len(predictions.columns) > 1 else False
    df["same_wrong_label"] = df.all_wrong & (predictions.nunique(axis=1) == 1)
    df["dice_bin"] = pd.cut(
        df.dice,
        [-1, 0.3, 0.6, 0.8, 0.9, 1.01],
        right=False,
        labels=["<0.3", "0.3-0.6", "0.6-0.8", "0.8-0.9", ">=0.9"],
    ).astype("string")
    for col in ("gt_largest_ml", "gt_volume_ml", "pred_volume_ml"):
        df[col + "_bin"] = pd.cut(
            df[col],
            [0, 1, 5, 10, 30, 100, np.inf],
            right=False,
            labels=["<1", "1-5", "5-10", "10-30", "30-100", ">=100"],
        ).astype("string")
    for col in ("gt_components", "pred_components"):
        df[col + "_bin"] = pd.cut(
            df[col], [-1, 0, 1, 3, 5, 10, np.inf], labels=["0", "1", "2-3", "4-5", "6-10", ">10"]
        ).astype("string")
    df["component_relation"] = np.select(
        [df.component_delta < 0, df.component_delta > 0], ["fewer", "more"], default="equal"
    )
    df["z_bin"] = df.spacing_z_mm.round(2)
    df["xy_bin"] = ((df.spacing_x_mm + df.spacing_y_mm) / 2).round(1)
    df["confidence_bin"] = pd.cut(
        df.confidence,
        [0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01],
        right=False,
        labels=["<0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-0.95", ">=0.95"],
    ).astype("string")
    df.to_csv(out / "patients.csv")
    predictions.to_csv(out / "predictions.csv")
    errors = df[df.error].sort_values("confidence", ascending=False)
    errors.to_csv(out / "errors.csv")
    errors[errors.high_error].to_csv(out / "high_confidence.csv")
    errors[errors.all_wrong].to_csv(out / "all_wrong.csv")
    for field in (
        "dice_bin",
        "gt_largest_ml_bin",
        "gt_volume_ml_bin",
        "pred_volume_ml_bin",
        "gt_components_bin",
        "pred_components_bin",
        "component_relation",
        "fold",
        "z_bin",
        "xy_bin",
        "confidence_bin",
        *META,
    ):
        grouped(df, field).to_csv(out / f"by_{field}.csv", index=False)
    pd.crosstab(df.gt_components_bin, df.pred_components_bin).to_csv(out / "component_counts.csv")
    compare = []
    for name in wrong:
        compare.append(
            {
                "model": name,
                "n": len(df),
                "errors": wrong[name].sum(),
                "shared_errors": (df.error & wrong[name]).sum(),
                "corrected": (df.error & ~wrong[name]).sum(),
                "lost": (~df.error & wrong[name]).sum(),
            }
        )
    pd.DataFrame(compare).to_csv(out / "model_errors.csv", index=False)
    focus = df[(df.true == "ICC") & (df.pred_components_bin == "2-3")]
    focus.to_csv(out / "icc_2_3.csv")
    rows = []
    for label, subset in [("ALL", df), *((c, df[df.true == c]) for c in CLASSES), ("ICC_2_3", focus)]:
        for state, group in subset.groupby("error"):
            rows.append(
                {
                    "diagnosis": label,
                    "error": state,
                    "n": len(group),
                    "median_dice": group.dice.median(),
                    "median_gt_ml": group.gt_volume_ml.median(),
                    "median_largest_ml": group.gt_largest_ml.median(),
                    "count_mismatch": (group.component_delta != 0).sum(),
                    "unmatched_pred_cases": (group.unmatched_pred > 0).sum(),
                    "missed_gt_cases": (group.missed_gt > 0).sum(),
                    "split_gt_cases": (group.split_gt > 0).sum(),
                    "merged_pred_cases": (group.merged_pred > 0).sum(),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out / "correct_vs_wrong.csv", index=False)
    print(table.round(3).to_string(index=False))
    summary = {
        "n": len(df),
        "errors": len(errors),
        "accuracy": float(1 - df.error.mean()),
        "confidence_threshold": threshold,
        "high_conf_errors": int(df.high_error.sum()),
        "included_models": len(wrong.columns),
        "all_wrong": int(df.all_wrong.sum()) if len(wrong.columns) > 1 else None,
        "same_wrong_label": int(df.same_wrong_label.sum()) if len(wrong.columns) > 1 else None,
        "icc_2_3": len(focus),
        "icc_2_3_errors": int(focus.error.sum()),
        "missing_metadata": {k: int(df[k].isna().sum()) for k in META},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Exploratory OOF analysis. Review model_inventory.csv and missing metadata. Results:", out)


def run(args):
    args.work, args.out = args.work.resolve(), args.out.resolve()
    marker = args.out / ".error_analysis"
    if args.out == args.work or (args.out.exists() and any(args.out.iterdir()) and not marker.is_file()):
        raise ValueError("Use a dedicated output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    marker.touch()
    args.extra = [path.resolve() for path in args.extra]
    ref = read_oof(args.work / "regions_multi/expanded2/per_patient.csv")
    predictions = models(args.work, args.out, ref, args.extra)
    print(f"Expanded2: {len(ref)} patients, {len(predictions.columns)} aligned classifiers", flush=True)
    features = collect(args, ref)
    report(ref.join(features, validate="one_to_one"), predictions, args.out, args.confidence)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--meta", type=Path, action="append", help="Patient metadata CSV with patient_id or ID"
    )
    parser.add_argument(
        "--dicom-dir", type=Path, help="Optional folder of patient .tar files, needs pydicom"
    )
    parser.add_argument(
        "--extra", type=Path, action="append", default=[], help="Additional aligned OOF CSV"
    )
    parser.add_argument("--confidence", type=float, default=0.90)
    args = parser.parse_args()
    args.out = args.out or args.work / "error_analysis"
    if not 0 <= args.confidence <= 1:
        parser.error("Expected --confidence between 0 and 1")
    run(args)
