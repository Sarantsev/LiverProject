"""CPU regression tests for the DoRA + Expanded2 screen."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_dora_expanded2 as fusion


class FusionTests(unittest.TestCase):
    def test_missing_mask_and_held_out_labels(self):
        rng = np.random.default_rng(9)
        y = np.arange(60) % 4
        tr, va = np.arange(48), np.arange(48, 60)
        vectors = rng.normal(size=(60, 4, 12))
        logits = rng.normal(size=(60, 4))
        radiomics = rng.normal(size=(60, 26))
        radiomics[48] = np.nan
        radiomics[49, 18:] = np.nan
        matrices = [radiomics[:, :18], radiomics]
        settings = dict(C=.01, phase_l2=.1, rank=8, local_l2=.1, expanded_l2=.01)
        p = fusion.fit_heads(vectors, logits, y, tr, va, matrices, settings)
        np.testing.assert_allclose(p.sum(-1), 1.)
        np.testing.assert_array_equal(p[1, 0], p[0, 0])
        np.testing.assert_allclose(p[2, 0], softmax(logits[48]))
        y[va] = 0
        np.testing.assert_allclose(p, fusion.fit_heads(vectors, logits, y, tr, va, matrices, settings))

    def test_align_by_id_and_reject_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"pred.csv"
            file.write_text("patient_id,fold\n02,4\n01,1\n")
            self.assertEqual(fusion.aligned(file, ["01", "02"]).fold.tolist(), [1, 4])
            with self.assertRaises(ValueError):
                fusion.aligned(file, ["01", "03"])
            file.write_text("patient_id,fold\n01,1\n01,2\n02,4\n")
            with self.assertRaises(ValueError):
                fusion.aligned(file, ["01", "02"])


if __name__ == "__main__":
    unittest.main()
