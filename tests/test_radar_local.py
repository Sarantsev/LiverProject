"""Run in the RADAR environment with PYTHONPATH=. python tests/test_radar_local.py."""
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_radar_local as local


class LocalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ct = Path(tmp.name) / "ct.nii.gz"
        self.mask = Path(tmp.name) / "mask.nii.gz"
        self.arr = np.zeros((8, 8, 5), dtype=np.uint8)
        self.affine = np.diag([1., 1., 5., 1.])
        nib.save(nib.Nifti1Image(self.arr + 70, self.affine), self.ct)

    def features(self):
        nib.save(nib.Nifti1Image(self.arr, self.affine), self.mask)
        return local.radiomics(self.ct, self.mask)

    def test_components_and_physical_volume(self):
        self.arr[:2, :2, :2] = 1
        self.arr[-1, -1, -1] = 1
        values = dict(zip(local.FIELDS, self.features()))
        self.assertAlmostEqual(np.expm1(values["log_volume_ml"]), .045)
        self.assertAlmostEqual(np.expm1(values["log_components"]), 2)
        self.assertAlmostEqual(values["largest_fraction"], 8/9)
        self.assertEqual(values["hu_mean"], 70)
        self.assertEqual(values["glcm_contrast"], 0)
        self.assertEqual(values["glcm_homogeneity"], 1)

    def test_empty_and_single_voxel(self):
        self.assertTrue(np.isnan(self.features()).all())
        self.arr[1, 1, 1] = 1
        self.assertTrue(np.isfinite(self.features()).all())

    def test_geometry_and_binary(self):
        self.arr[0, 0, 0] = 2
        with self.assertRaisesRegex(ValueError, "binary"):
            self.features()
        self.affine[0, 3] = 5
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.features()

    def test_train_only_and_empty_fallback(self):
        rng = np.random.default_rng(7)
        tr, va = np.arange(20), np.arange(20, 24)
        x = rng.normal(size=(24, 3, 16))
        features = rng.normal(size=(24, len(local.FIELDS)))
        features[20] = np.nan
        pc, z, good = local.designs(x, features, tr, 5)
        pred, fused = local.predict_pair(rng.normal(size=(24, 4)), pc, z, good,
                                         np.arange(24) % 4, tr, va, 5, 1., .1)
        np.testing.assert_array_equal(pred[0], fused[0])
        features[va] = 1000
        x[va] = 1000
        pc2, z2, _ = local.designs(x, features, tr, 5)
        np.testing.assert_allclose(z[tr], z2[tr])
        np.testing.assert_allclose(pc[tr], pc2[tr])


if __name__ == "__main__":
    unittest.main()
