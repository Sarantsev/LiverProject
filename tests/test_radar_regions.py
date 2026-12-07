"""Synthetic checks for portal shells and registered phase differences."""
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, shift

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_radar_regions as regions


class RegionTests(unittest.TestCase):
    def test_physical_shells(self):
        mask = np.zeros((13, 13, 3), dtype=np.uint8)
        self.assertIsNone(regions.regions(mask, [1, 1, 5]))
        mask[6, 5:7, 1] = 1
        mask[8, 6, 1] = 1
        crop, rois = regions.regions(mask, [1, 1, 5])
        for radius in (2, 3, 5):
            full = np.zeros_like(mask)
            full[crop] = rois[f"ring{radius}"]
            self.assertFalse((full & mask).any())
            self.assertTrue(full[6, 6+radius, 1])
            self.assertEqual(bool(full[6, 6, 2]), radius == 5)
        np.testing.assert_array_equal(rois["expanded2"], rois["core"] | rois["ring2"])

    def test_constant_region(self):
        x = np.full((3, 3, 3), -10.)
        np.testing.assert_allclose(regions.stats(x, x < 0), [-10, 0, -10, -10, -10, 0, 0, 1])

    def test_rigid_alignment_and_subtraction_signs(self):
        import SimpleITK as sitk
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        grid = np.indices((80, 80, 32))
        v = gaussian_filter(np.random.default_rng(0).normal(size=grid.shape[1:]), (2, 2, 1))*300+75
        m = (((grid-np.array([40, 40, 16])[:, None, None, None]) /
              np.array([7, 8, 4])[:, None, None, None])**2).sum(0) < 1
        v[m] -= 50
        paths = {}
        with tempfile.TemporaryDirectory() as d:
            for name, data in (("portal", v), ("non_contrast", shift(v, (3, -2, 0))-30),
                               ("arterial", shift(v, (-2, 1, 0))+10), ("mask", m.astype("uint8"))):
                paths[name] = str(Path(d)/(name+".nii.gz"))
                nib.save(nib.Nifti1Image(data, np.diag([1., 1., 4., 1.])), paths[name])
            row, qc = regions.features(paths, paths["mask"], True)
        self.assertEqual(qc["status"], "ok")
        np.testing.assert_allclose([row[k+"_mean"] for k in ("ap_nc", "vp_nc", "ap_vp")],
                                   [40, 30, 10], atol=2)


if __name__ == "__main__":
    unittest.main()
