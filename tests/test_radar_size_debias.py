import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_radar_size_debias as app


class Sizes(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(74)
        n = 100
        self.y = np.arange(n) % 4
        self.folds = np.arange(n) % 5
        self.x = rng.normal(size=(n, 8))
        self.diff = rng.normal(size=(n, 3, 5))
        m = rng.normal(size=(n, len(app.FULL)))
        m[:, 0] = np.log1p(
            np.tile([10.0, 10.0, 10.0, 10.0, 50.0, 50.0, 50.0, 50.0, 160.0, 160.0, 160.0, 160.0], 9)[:n]
        )
        m[:, 2] = rng.uniform(0.2, 1, n)
        m[0] = np.nan
        m[5, len(app.CORE) :] = np.nan
        self.m = [m[:, : len(app.CORE)], m]
        self.cfg = {"C": 0.1, "rank": 4, "phase_l2": 0.1, "local_l2": 0.01, "expanded_l2": 0.01}

    def test_matching(self):
        pairs = app.match(
            np.array([10, 12, 9, 11, 0, 10, 100]),
            np.array([0, 0, 0, 0, 0, 1, 0]),
            np.array([1, 1, 2, 2, 1, 2, 2]),
            1,
            2,
            1.25,
        )
        np.testing.assert_array_equal(pairs, [[0, 2], [1, 3]])
        self.assertEqual(
            app.match(np.array([10, 20]), np.zeros(2), np.array([1, 2]), 1, 2, 1.25).shape, (0, 2)
        )
        np.testing.assert_array_equal(app.size_groups(np.array([0, 20, 30, 100])), [3, 0, 1, 2])

    def test_features(self):
        tr = np.arange(80)
        m = self.m[1]
        for name, n in [("remove_size", 25), ("remove_shape", 20), ("intensity_only", 14)]:
            z, _, _ = app.design(m, tr, name)
            self.assertEqual(z.shape, (100, n))
        z, good, valid = app.design(m, tr, "residualized")
        self.assertFalse(z[~good].any())
        np.testing.assert_allclose(m[valid, 0] @ z[valid], 0, atol=1e-9)
        m[80:] += 5
        np.testing.assert_allclose(app.design(m, tr, "residualized")[0][tr], z[tr])

    def test_balanced_equivalent_equal_counts(self):
        b = np.zeros((100, 4))
        w = app.grouped_fit(self.x, b, self.y, self.y, 0.1, False)
        np.testing.assert_allclose(w, app.rr.residual(self.x, b, self.y, (0.1,)), atol=1e-5)
        for robust in (False, True):
            idx = np.r_[np.arange(100), np.flatnonzero(self.y == 2)]
            w = app.grouped_fit(self.x, b, self.y, self.y, 0.1, robust)
            v = app.grouped_fit(self.x[idx], b[idx], self.y[idx], self.y[idx], 0.1, robust)
            np.testing.assert_allclose(w, v, atol=1e-5)

    def test_no_validation_labels(self):
        tr, va = np.arange(80), np.arange(80, 100)

        def fit(y):
            return app.fit_fold(self.x, self.diff, self.m, self.cfg, y, tr, va)

        changed = self.y.copy()
        changed[va] = (changed[va] + 1) % 4
        np.testing.assert_allclose(fit(self.y), fit(changed))

    def test_reports(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            ref = np.zeros((100, 4))
            for f in range(5):
                tr = np.flatnonzero(self.folds != f)
                logits, base = app.spatial.base_logits(self.x, self.diff, self.m, self.cfg, self.y, tr)
                ix = self.folds == f
                ref[ix] = app.softmax(base[ix], axis=1)
                np.testing.assert_allclose(base[0], logits[0])
            data = (
                [],
                {},
                np.arange(100).astype(str),
                ["HCC", "ICC", "Metastasis", "HH"],
                self.folds,
                self.y,
                self.x,
                self.diff,
                self.m,
                [self.cfg] * 5,
                ref,
            )
            with patch.object(app.spatial, "inputs", return_value=data):
                app.run(SimpleNamespace(out=out, max_ratio=1.25))
            self.assertEqual(len(pd.read_csv(out / "summary.csv")), 8)
            self.assertEqual(len(pd.read_csv(out / "matched.csv")), 8)
            self.assertGreater(len(pd.read_csv(out / "pairs.csv")), 0)
            table = pd.read_csv(out / "by_size.csv")
            self.assertTrue((table.groupby("model").n.sum() == 100).all())


if __name__ == "__main__":
    with app.threadpool_limits(limits=1):
        unittest.main()
