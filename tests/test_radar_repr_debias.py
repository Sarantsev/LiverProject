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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_radar_repr_debias as app


class Representation(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(35)
        self.y = np.arange(100) % 4
        self.folds = np.arange(100) % 5
        self.t = rng.uniform(0.1, 6.0, 100)
        self.x = rng.normal(size=(100, 12))
        self.x[:, 0] += self.t
        self.diff = rng.normal(size=(100, 3, 12))
        m = rng.normal(size=(100, 26))
        m[:, 0] = self.t
        m[0] = np.nan
        self.m = [m[:, :18], m]
        self.cfg = {"C": 0.1, "rank": 4, "phase_l2": 0.1, "local_l2": 0.01, "expanded_l2": 0.1}

    def test_covariance(self):
        for n in (9, 80):
            ix = np.arange(n)
            outputs = dict(app.erase(self.x, self.t, self.y, ix))
            for name in ("leace", "residualized"):
                cross = (self.t[ix] - self.t[ix].mean()) @ outputs[name][ix]
                np.testing.assert_allclose(cross, 0, atol=1e-8)
            for c in range(4):
                j = ix[self.y[ix] == c]
                cross = (self.t[j] - self.t[j].mean()) @ outputs["conditional"][j]
                np.testing.assert_allclose(cross, 0, atol=1e-8)
            np.testing.assert_allclose(outputs["soft_50"], 0.5 * (self.x + outputs["linear_projection"]))
            w = app.Ridge(alpha=app.ALPHA).fit(self.x[ix], self.t[ix]).coef_
            np.testing.assert_allclose(
                (outputs["linear_projection"] - self.x[ix].mean(0)) @ w, 0, atol=1e-8
            )

    def test_no_validation_labels(self):
        tr, va = np.arange(80), np.arange(80, 100)

        def fit(y):
            return app.fold(self.x, self.diff, self.m, self.cfg, y, tr, va, 10, 3, 0.2)

        changed = self.y.copy()
        changed[va] = (changed[va] + 1) % 4
        p, a = fit(self.y)
        q, b = fit(changed)
        np.testing.assert_allclose(p, q)
        for key in a:
            np.testing.assert_allclose(a[key], b[key])
        self.assertGreater(abs(p[-3] - p[-2]).max(), 1e-8)

    def test_volume_at_inference(self):
        ix = np.arange(80)
        other = self.t.copy()
        other[80:] += 5
        a, b = [dict(app.erase(self.x, t, self.y, ix)) for t in (self.t, other)]
        for key in a:
            np.testing.assert_allclose(a[key][ix], b[key][ix])
            if key != "residualized":
                np.testing.assert_allclose(a[key], b[key])

    def test_reports(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            ref = np.zeros((100, 4))
            for f in range(5):
                tr = np.flatnonzero(self.folds != f)
                _, logits = app.spatial.base_logits(self.x, self.diff, self.m, self.cfg, self.y, tr)
                ix = self.folds == f
                ref[ix] = app.softmax(logits[ix], axis=1)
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
                app.run(SimpleNamespace(out=out, seed=42, epochs=2, weight=0.2))
            self.assertEqual(len(pd.read_csv(out / "summary.csv")), len(app.METHODS))
            self.assertEqual(len(pd.read_csv(out / "probe_oof.csv")), 99)
            self.assertEqual(len(pd.read_csv(out / "probes.csv")), 15)
            self.assertEqual(len(pd.read_csv(out / "vs_adapter/summary.csv")), 2)
            self.assertTrue((pd.read_csv(out / "by_size.csv").groupby("model").n.sum() == 100).all())


if __name__ == "__main__":
    with app.threadpool_limits(limits=1):
        unittest.main()
