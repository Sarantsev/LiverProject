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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import train_radar_decisions as app


class Decisions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.classes = ["HCC","ICC","Metastasis","HH"]
        self.ids = np.arange(80)
        self.y = self.ids % 4
        self.folds = self.ids % 5
        self.portal = rng.normal(size=(80,16))
        self.diff = rng.normal(size=(80,3,16))
        self.matrices = [rng.normal(size=(80,k)) for k in (18,26)]
        self.matrices[1][:5] = np.nan
        self.matrices[0][0] = np.nan
        self.cfg = dict(C=.1, rank=5, phase_l2=.1, local_l2=.1, expanded_l2=.01)
        self.ref = np.zeros((80,4))
        for f in range(5):
            head = app.expanded2.fit_head(self.portal, self.diff, self.matrices, self.cfg,
                                          self.y, self.ids[self.folds != f])
            va = self.folds == f
            self.ref[va] = app.expanded2.predict_head(head, self.portal[va], self.diff[va],
                                                      [m[va] for m in self.matrices])

    def test_held_out_labels(self):
        tr, va = self.ids[self.folds != 0], self.ids[self.folds == 0]
        def predict():
            return app.fold_predictions(self.portal, self.diff, self.matrices, self.cfg,
                                        self.y, tr, va, self.classes, self.ref[va])
        p, pred, params = predict()
        self.y[va] = (self.y[va]+1) % 4
        p2, pred2, params2 = predict()
        np.testing.assert_allclose(p, p2)
        np.testing.assert_array_equal(pred, pred2)
        self.assertEqual(params, params2)
        self.ref[va] = .25
        with self.assertRaises(AssertionError):
            predict()

    def test_bias_and_cost(self):
        p = np.eye(4)[self.y]*.9 + .025
        p[self.y==1] = [.01,.47,.51,.01]
        probs, calls, _ = app.rules(p, self.y, p, self.classes)
        for j in (-1,-2):
            np.testing.assert_array_equal(probs[j], p)
            np.testing.assert_array_equal(calls[j], self.y)
        self.assertFalse(np.array_equal(calls[0], self.y))

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            inputs = ([], {}, self.ids, self.classes, self.folds, self.y, self.portal,
                      self.diff, self.matrices, [self.cfg]*5, self.ref)
            with patch.object(app.spatial, "inputs", return_value=inputs), contextlib.redirect_stdout(io.StringIO()):
                app.run(SimpleNamespace(out=out))
            table = pd.read_csv(out/"summary.csv").set_index("model")
            self.assertEqual(list(table.index), list(app.NAMES))
            self.assertEqual(len(list(out.glob("rules_fold*.json"))),5)
            for name in app.NAMES:
                results = pd.read_csv(out/name/"per_patient.csv")
                self.assertEqual(len(results),80)
                self.assertAlmostEqual(table.loc[name,"macro_f1"],
                    app.f1_score(results.true,results.pred,average="macro"))
            self.assertEqual(table.loc["pair_cost","auc"],table.loc["expanded2","auc"])


if __name__ == "__main__":
    unittest.main()
