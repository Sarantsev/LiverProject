import contextlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import error_analysis as app


def masks(root, name, gt, pred):
    files = []
    for key, array in (("ct", gt), ("gt", gt), ("pred", pred)):
        path = root / key / (name + ".nii.gz")
        path.parent.mkdir(exist_ok=True)
        nib.save(nib.Nifti1Image(array.astype("uint8"), np.diag([1.0, 2.0, 5.0, 1.0])), path)
        files.append(path)
    return files


class ErrorTests(unittest.TestCase):
    def test_native_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = np.zeros((9, 9, 9))
            gt[1:6, 2, 2] = 1
            pred = gt.copy()
            pred[3, 2, 2] = 0
            pred[8, 8, 8] = 1
            paths = masks(Path(tmp), "x", gt, pred)
            result = app.measure(*paths)
            self.assertAlmostEqual(result["dice"], 0.8)
            self.assertAlmostEqual(result["gt_volume_ml"], 0.05)
            self.assertEqual(result["split_gt"], 1)
            self.assertEqual(result["pred_components"], 3)
            self.assertEqual(result["unmatched_pred"], 1)
            inverse = app.measure(paths[0], paths[2], paths[1])
            self.assertEqual(inverse["merged_pred"], 1)
            self.assertEqual(inverse["missed_gt"], 1)
            nib.save(nib.Nifti1Image(pred, np.eye(4)), paths[2])
            with self.assertRaises(ValueError):
                app.measure(*paths)

    def test_empty_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = np.zeros((4, 4, 4))
            result = app.measure(*masks(Path(tmp), "empty", empty, empty))
            self.assertIsNone(result["dice"])
            self.assertEqual(result["missed_gt"], 0)
            self.assertEqual(result["pred_components"], 0)

    def test_metadata(self):
        ids = ["M:01", "M:02"]
        df = app.metadata(pd.DataFrame({"ID": ["02"], "Hospital": ["A"], "KVP": ["120"]}), ids)
        self.assertTrue(pd.isna(df.loc["M:01", "center"]))
        self.assertEqual(df.loc["M:02", "center"], "A")
        self.assertEqual(df.loc["M:02", "kvp"], "120")

    def test_dicom(self):
        try:
            import pydicom
        except ImportError:
            self.skipTest("Optional pydicom")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = pydicom.Dataset()
            ds.file_meta = pydicom.FileMetaDataset()
            ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
            ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
            ds.file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
            ds.InstitutionName = "A"
            ds.KVP = 120
            ds.PatientName = "SHOULD_NOT_BE_READ"
            ds.save_as(root / "test.dcm", enforce_file_format=True)
            with tarfile.open(root / "scan.tar", "w") as tar:
                tar.add(root / "test.dcm", arcname="DICOM/pvp/test.dcm")
            self.assertEqual(app.dicom_header(root / "scan.tar"), {"center": "A", "kvp": "120"})

    def test_all_reports(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = SimpleNamespace(
                work=root,
                out=root / "out",
                config=root / "config.yaml",
                meta=[],
                dicom_dir=None,
                extra=[],
                confidence=0.9,
            )
            args.config.write_text(f"data:\n  manifest: {root}/manifest.csv\n")
            ids = [f"M:{i}" for i in range(10)]
            spec = {
                "mode": "screen",
                "patients": ids,
                "classes": app.CLASSES,
                "masks": [],
                "splits": [{"val": []} for _ in range(5)],
            }
            rows, manifest = [], []
            for i, pid in enumerate(ids):
                gt = np.zeros((8, 8, 8))
                gt[1:3, 1:3, 1:3] = 1
                pred = gt.copy()
                if i == 0:
                    pred[:] = 0
                if i == 1:
                    pred[6, 6, 6] = 1
                ct, lab, auto = masks(root, "M_" + str(i), gt, pred)
                spec["masks"].append(app.stamp(auto))
                spec["splits"][i % 5]["val"].append("M_" + str(i))
                label = app.CLASSES[i % 4]
                manifest.append(
                    {
                        "patient_id": pid,
                        "tumor_type": label,
                        "phase": "portal",
                        "image_path": ct,
                        "mask_path": lab,
                    }
                )
                guess = "HH" if i < 2 else label
                rows.append(
                    dict(
                        patient_id=pid,
                        fold=i % 5,
                        true=label,
                        pred=guess,
                        **{"p_" + c: 0.94 if c == guess else 0.02 for c in app.CLASSES},
                    )
                )
            pd.DataFrame(manifest).to_csv(root / "manifest.csv", index=False)
            (root / "local_screen").mkdir()
            (root / "local_screen/protocol.json").write_text(json.dumps(spec))

            def save(name, frame):
                folder = root / name
                folder.mkdir(parents=True)
                frame.to_csv(folder / "per_patient.csv", index=False)

            base = pd.DataFrame(rows)
            save("regions_multi/expanded2", base)
            save("rl_oracle_v4", base)
            save("missing", base.iloc[:-1])
            save("wrong_fold", base.assign(fold=(base.fold + 1) % 5))
            other = base.copy()
            other.loc[0, "pred"] = "HCC"
            other.loc[1, "pred"] = "Metastasis"
            save("decision_rules/pair_cost", other.iloc[::-1])
            with patch.object(app, "measure", wraps=app.measure) as compute:
                app.run(args)
                self.assertEqual(compute.call_count, 10)
            with patch.object(app, "measure", side_effect=AssertionError):
                app.run(args)
            summary = json.loads((args.out / "summary.json").read_text())
            self.assertEqual(summary["included_models"], 2)
            self.assertEqual(summary["errors"], 2)
            self.assertEqual(summary["high_conf_errors"], 2)
            self.assertEqual(summary["all_wrong"], 1)
            self.assertEqual(summary["same_wrong_label"], 0)
            self.assertEqual(summary["icc_2_3_errors"], 1)
            self.assertEqual(summary["missing_metadata"]["center"], 10)
            patients = pd.read_csv(args.out / "patients.csv")
            self.assertEqual(patients.loc[0, "dice"], 0)
            self.assertEqual(patients.loc[1, "unmatched_pred"], 1)
            self.assertEqual(pd.read_csv(args.out / "all_wrong.csv").patient_id.tolist(), ["M:1"])
            masks_oof = spec["masks"]
            masks_oof[0], masks_oof[5] = masks_oof[5], masks_oof[0]
            (root / "local_screen/protocol.json").write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "incorrect OOF mask"):
                app.run(args)


if __name__ == "__main__":
    unittest.main()
