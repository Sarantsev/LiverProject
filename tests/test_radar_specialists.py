"""Run with PYTHONPATH=. in the RADAR environment with xgboost installed."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_radar_specialists as sp


class SpecialistTests(unittest.TestCase):
    def test_pair_and_fallback(self):
        p = np.array([[.08, .38, .52, .02], [.3, .1, .1, .5], [1., 0., 0., 0.]])
        q = np.array([.7, np.nan, .8])
        np.testing.assert_array_equal(sp.blend(p, q, 0., (1, 2)), p)
        result = sp.blend(p, q, 1., (1, 2))
        np.testing.assert_allclose(result[0], [.08, .63, .27, .02])
        np.testing.assert_array_equal(result[1:], p[1:])
        np.testing.assert_array_equal(result[:, [0, 3]], p[:, [0, 3]])
        np.testing.assert_allclose(result.sum(1), 1.)

    def test_tied_scores_disable_correction(self):
        y = np.arange(4)
        p = np.eye(4)
        _, alpha, _ = sp.select(p, y, np.full((2, 4), .8), (1, 2))
        self.assertEqual(alpha, 0.)

    def test_train_only_pair_no_test_label_gate(self):
        x = np.random.default_rng(8).normal(size=(80, 9))
        x[0, 0] = x[1, 0] = x[73, 0] = np.nan
        tr, va = np.arange(72), np.arange(72, 80)
        y = np.arange(80) % 4
        for tree, grid in [(False, [.01]), (True, [(5, 2)])]:
            a, cols, n = sp.binary(x, y, tr, va, (1, 2), grid, tree)
            self.assertEqual(n, 35)
            self.assertEqual(np.isfinite(a).sum(), 7)
            self.assertTrue(np.isnan(a[0, 1]))
            changed = y.copy()
            changed[va] = 0
            b, other_cols, _ = sp.binary(x, changed, tr, va, (1, 2), grid, tree)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(cols, other_cols)

    def test_no_outer_validation_in_inner_fits(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(100, 7))
        y = np.arange(100) % 4
        tr, va = np.arange(80), np.arange(80, 100)
        baseline = rng.dirichlet(np.ones(4), size=len(y))
        matrices = {m: x for m in sp.METHODS}

        def mock_base(portal, diff, matrix, target, a, b):
            self.assertFalse(np.intersect1d(np.r_[a, b], va).size)
            self.assertFalse(np.intersect1d(a, b).size)
            return np.full((2, len(b), 4), .25), {}

        with patch.object(sp.local, "fit", mock_base), patch.object(sp, "CS", (.01,)), \
                patch.object(sp, "TREES", ((5, 2),)):
            preds, params = sp.fit_fold(x, x, matrices, y, baseline, tr, va, (1, 2), list(range(7)))
            y[va] = 0
            baseline[tr] = np.nan
            other, settings = sp.fit_fold(x, x, matrices, y, baseline, tr, va, (1, 2), list(range(7)))
        np.testing.assert_allclose(preds, other)
        self.assertEqual(settings, params)
        np.testing.assert_array_equal(preds[-1], preds[sp.OUTPUTS.index(params["inner_selected"])])


if __name__ == "__main__":
    unittest.main()
