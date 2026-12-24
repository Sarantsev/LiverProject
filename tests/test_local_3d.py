import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_local_3d as app


class LocalTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_extract(self):
        shape = (48, 48, 24)
        affine = np.diag([1.0, 1.0, 5.0, 1.0])
        paths = {}
        for i, p in enumerate(app.PHASES):
            paths[p] = self.root / (p + ".nii.gz")
            nib.save(nib.Nifti1Image(np.full(shape, 75 + 10 * i, dtype=np.float32), affine), paths[p])
        m = np.zeros(shape, dtype=np.uint8)
        label = self.root / "mask.nii.gz"
        nib.save(nib.Nifti1Image(m, affine), label)
        self.assertEqual(app.extract(paths, label)[1]["status"], "empty")
        m[10:30, 10:30, 5:12] = 1
        m[0, 0, 0] = 1
        nib.save(nib.Nifti1Image(m, affine), label)

        def align(fixed, path, crop, *args):
            return np.asarray(nib.load(path).dataobj[crop])

        with patch.object(app.regions, "align", side_effect=align):
            x, qc = app.extract(paths, label)
        self.assertEqual(qc["voxels"], 2800)
        self.assertEqual(x.shape, (10, 32, 96, 96))
        self.assertTrue(x[8].any() and x[9].any())
        self.assertFalse((x[8] * x[9]).any())
        np.testing.assert_allclose(x[:4, 1, 1, 1], np.arange(4) * 10 / 275, atol=0.001)
        with patch.object(app.regions, "align", side_effect=RuntimeError("failed")):
            self.assertEqual(app.extract(paths, label)[1]["status"], "registration_failed")

    def test_models(self):
        for name in app.NETS:
            net = app.Encoder(name)
            x = torch.randn(1, 10 if name == "multiscale" else 6, *app.SHAPE)
            x[:, -2:] = (x[:, -2:] > 0).float()
            logits, h = net(x)
            self.assertEqual(logits.shape, (1, 4))
            self.assertEqual(h.shape[1], 256 if name in ("multiscale", "core_rim") else 128)
            logits.sum().backward()
            self.assertTrue(
                all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            )

    def test_split(self):
        ids = np.arange(100)
        ok = ids > 7
        for f in range(5):
            fit, stop, tr, val = app.split(ids % 5, ok, ids % 4, f, 42)
            self.assertFalse(set(fit) & set(stop))
            self.assertEqual(set(tr), set(fit) | set(stop))
            self.assertFalse(set(tr) & set(val))
            self.assertEqual(set(tr) | set(val), set(ids[ok]))

    def test_reports(self):
        rng = np.random.default_rng(12)
        n = 40
        ids = np.arange(n).astype(str)
        y, folds = np.arange(n) % 4, np.arange(n) % 5
        portal, diff = rng.normal(size=(n, 6)), rng.normal(size=(n, 3, 6))
        matrices = [rng.normal(size=(n, 4)), rng.normal(size=(n, 6))]
        cfg = {"C": 0.1, "rank": 4, "phase_l2": 0.1, "local_l2": 0.1, "expanded_l2": 0.1}
        ref = np.zeros((n, 4))
        for f in range(5):
            _, base = app.spatial.base_logits(portal, diff, matrices, cfg, y, np.flatnonzero(folds != f))
            ref[folds == f] = app.softmax(base[folds == f], axis=1)
        files = []
        for i in range(n):
            path = self.root / f"{i}.npy"
            np.save(path, rng.normal(size=(10, 16, 32, 32)).astype("float16"))
            files.append(path)
        args = SimpleNamespace(
            out=self.root / "out",
            device="cpu",
            workers=0,
            batch_size=4,
            no_amp=True,
            epochs=1,
            patience=2,
            models=["resnet10"],
            seed=42,
            prepare_only=False,
        )
        data = (
            [],
            {},
            ids,
            ["HCC", "ICC", "Metastasis", "HH"],
            folds,
            y,
            portal,
            diff,
            matrices,
            [cfg] * 5,
            ref,
        )
        with (
            patch.object(app.spatial, "inputs", return_value=data),
            patch.object(app, "prepare", return_value=(files, np.arange(n) > 0)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            app.run(args)
            with patch.object(app, "train", side_effect=AssertionError):
                app.run(args)
        report = args.out / "subset_resnet10"
        self.assertEqual(len(app.pd.read_csv(report / "summary.csv")), 3)
        self.assertEqual(len(app.pd.read_csv(report / "usable_only/resnet10/per_patient.csv")), n - 1)
        frame = app.pd.read_csv(report / "expanded2_resnet10/per_patient.csv")
        np.testing.assert_allclose(frame.filter(regex="^p_").values[0], ref[0])

    def test_train_resume(self):
        files = []
        rng = np.random.default_rng(32)
        for i in range(12):
            path = self.root / f"{i}.npy"
            np.save(path, rng.normal(size=(10, 16, 32, 32)).astype("float16"))
            files.append(path)
        args = SimpleNamespace(device="cpu", workers=0, batch_size=2, no_amp=True, epochs=1, patience=2)

        def run(y):
            return app.train(
                args,
                files,
                "resnet10",
                y,
                np.arange(4),
                np.arange(4, 8),
                np.arange(8),
                np.arange(8, 12),
                np.zeros((12, 4)),
                12,
                self.root,
            )

        y = np.arange(12) % 4
        first = run(y)
        y[8:] = 0
        again = run(y)
        for key in ("local", "fused"):
            np.testing.assert_allclose(first[key].sum(1), 1)
            np.testing.assert_allclose(first[key], again[key])
        args.epochs = 2
        run(y)
        self.assertEqual(torch.load(self.root / "last.pt", weights_only=True)["epoch"], 2)


if __name__ == "__main__":
    unittest.main()
