from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import refit_radar_last_block as app


class RefitTests(unittest.TestCase):
    def test_order_and_anchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(8):
                paths.append(Path(tmp)/f"{i}.pt")
                torch.save(dict(original=torch.full((256,), 10.), index=i), paths[-1])

            def encode(block, tail, records, device):
                return torch.stack([r["original"] + block*r["index"] for r in records])

            with patch.object(app.lb, "encode", encode):
                change = app.extract_changes([0, 1, 2], None, paths, "cpu")
            self.assertEqual(change.shape, (3, 2, 4, 256))
            np.testing.assert_array_equal(change[0], 0)
            portal, diff = app.adapted_features(np.zeros((2,256)), np.zeros((2,3,256)), change[2])
            np.testing.assert_array_equal(portal[:,0], [4,12])
            np.testing.assert_array_equal(diff[:,:,0], [[-4,-2,2]]*2)

    def test_refit_isolated_from_validation_labels(self):
        rng = np.random.default_rng(73)
        n = 60
        folds = np.arange(n) % 5
        y = np.arange(n) % 4
        portal = rng.normal(size=(n,256))
        diff = rng.normal(size=(n,3,256))
        change = rng.normal(scale=.01, size=(n,4,256))
        matrices = [rng.normal(size=(n,k)) for k in (18,26)]
        matrices[1][:6] = np.nan
        matrices[0][0] = np.nan
        cfg = dict(C=.1, rank=5, phase_l2=.1, local_l2=.1, expanded_l2=.01)
        va = np.flatnonzero(folds == 0)
        head = app.expanded2.fit_head(portal, diff, matrices, cfg, y, np.flatnonzero(folds != 0))
        ref = app.expanded2.predict_head(head, portal, diff, matrices)
        shift = np.einsum("bpd,pdc->bc", change, app.lb.linear_map(head))
        old = softmax(np.log(ref[va])+shift[va], axis=1)
        checkpoint = dict(indices=torch.tensor(va), pred=torch.tensor(old))

        def fit(delta):
            return app.refit_fold(0, folds, y, portal, diff, matrices, cfg, delta, head, checkpoint, ref)

        _, _, pred, state = fit(change)
        np.testing.assert_allclose(pred.sum(1), 1)
        self.assertFalse(np.allclose(pred, old))
        y[va] = (y[va]+1) % 4
        _, _, second, other = fit(change)
        np.testing.assert_allclose(pred, second)
        for key in state:
            np.testing.assert_allclose(state[key], other[key])
        with self.assertRaises(AssertionError):
            fit(change*0)
        checkpoint["indices"] = torch.tensor(va[::-1].copy())
        with self.assertRaises(AssertionError):
            fit(change)


if __name__ == "__main__":
    unittest.main()
