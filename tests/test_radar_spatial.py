"""CPU tests for RADAR coordinate mapping, masked pooling and train-only transforms."""
from pathlib import Path
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_radar_spatial as s


class SpatialTests(unittest.TestCase):
    def test_las_resize_and_small_focus(self):
        with tempfile.TemporaryDirectory() as folder:
            scan, pred = Path(folder)/"ct.nii.gz", Path(folder)/"mask.nii.gz"
            shape = (20, 16, 8)
            # RPS -> LAS flips both in-plane axes. Physical z spacing is 5 mm.
            affine = np.diag([.5, -.5, 5., 1.])
            x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            nib.save(nib.Nifti1Image(x, affine), scan)
            y = np.zeros(shape, dtype=np.uint8)
            nib.save(nib.Nifti1Image(y, affine), pred)
            self.assertIsNone(s.prepare(scan, pred))
            y[5, 6, 2] = 1
            nib.save(nib.Nifti1Image(y, affine), pred)
            v, (core, ring) = s.prepare(scan, pred)
            self.assertEqual(tuple(v.shape), (1, 1, 8, 8, 10))
            np.testing.assert_allclose(core, [[2, 4.25, 6.75]])
            self.assertFalse(np.any(np.all(ring == core[0], axis=1)))
            affine[2, 3] = 3
            nib.save(nib.Nifti1Image(y, affine), pred)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                s.prepare(scan, pred)

    def test_overlapping_windows_count_once(self):
        points = np.random.default_rng(1).uniform([0, 0, 0], [160, 400, 90], (500, 3))
        hits = np.zeros(len(points))
        for start, mask in s.windows((161, 401, 91), points, s.WINDOW):
            hits[mask] += 1
            self.assertTrue(((points[mask]-start >= 0) & (points[mask]-start < s.WINDOW)).all())
        np.testing.assert_array_equal(hits, np.ones(len(points)))

    def test_interpolated_moments(self):
        z, y, x = np.indices((4, 5, 6))
        feature = torch.tensor((100*z+10*y+x)[None, None], dtype=torch.float32)
        p = np.array([[2, 8, 16], [3, 20, 28]])
        got = s.moments(feature, p, (2, 8, 8))
        expected = np.array([112, 178.5])
        np.testing.assert_allclose(got[:, 0], [expected.sum(), (expected**2).sum()], rtol=1e-6)

    def test_train_only_pca(self):
        x = np.random.default_rng(2).normal(size=(60, 256))
        tr = np.arange(48)
        x[0] = x[48] = np.nan
        valid, z = s.reduce_spatial(x, tr)
        self.assertEqual(len(valid), 47)
        self.assertTrue((z[[0, 48]] == 0).all())
        x[48:] = 1e6
        _, other = s.reduce_spatial(x, tr)
        np.testing.assert_allclose(z[tr], other[tr])


if __name__ == "__main__":
    unittest.main()
