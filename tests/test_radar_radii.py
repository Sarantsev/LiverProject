import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import train_radar_radii as app


class RadiiTest(unittest.TestCase):
    def test_physical_radius(self):
        mask = np.zeros((55,55,15), bool)
        mask[25:30,25:30,7] = True
        mask[31,27,7] = True
        areas = {}
        for r, crop, roi in app.rois(mask, np.array([1.,1.,5.])):
            full = np.zeros_like(mask)
            full[crop] = roi
            areas[r] = full
        self.assertEqual(areas[-2].sum(), 1)
        self.assertEqual(areas[-3].sum(), 0)
        self.assertEqual(areas[0].sum(), 25)
        self.assertFalse(areas[2][27,27,8])
        self.assertTrue(areas[5][27,27,8])
        self.assertFalse(areas[20][31,27,7])
        self.assertEqual(sorted(x.sum() for x in areas.values()), [x.sum() for x in areas.values()])

    def test_original_features_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            ct, lab = Path(tmp)/"ct.nii.gz", Path(tmp)/"mask.nii.gz"
            affine = np.diag([.75,.75,5.,1.])
            mask = np.zeros((64,64,16), np.uint8)
            image = np.random.default_rng(15).normal(size=mask.shape).astype("f")*100
            nib.save(nib.Nifti1Image(image, affine), ct)
            nib.save(nib.Nifti1Image(mask, affine), lab)
            self.assertTrue(np.isnan(app.extract(ct,lab)[0]).all())
            mask[21:39,19:41,3:11] = 1
            nib.save(nib.Nifti1Image(mask, affine), lab)
            values, _ = app.extract(ct,lab)
            old, _ = app.regions.features({"portal":ct},lab,False)
            expected = [old[k] for k in app.regions.groups(False)["expanded2"]]
            np.testing.assert_allclose(values[app.RADII.index(2)], expected)

    def test_fold_replay_and_selection(self):
        rng = np.random.default_rng(3)
        y = np.arange(80)%4
        x, d, lesion = [rng.normal(size=(80,k)) for k in (8,12,18)]
        lesion[0] = np.nan
        train, val = np.arange(64), np.arange(64,80)
        cfg = dict(rank=4, phase_l2=.1, local_l2=.1)
        matrices = {name: np.column_stack([lesion, rng.normal(size=(80,8*len(r)))])
                    for name,r in app.GROUPS.items()}
        matrices["radius_-3mm"][:] = np.nan
        def fit():
            return app.fold(x,d,y,train,val,lesion,matrices,cfg)
        with patch.object(app.rr, "probe", lambda x,y: (LogisticRegression().fit(x,y),1)), \
             patch.object(app.rr, "LAMBDAS", (.1,1.)):
            p, chosen = fit()
            base = app.regions.BASE
            ref = np.zeros((80,4))
            ref[val] = p[app.NAMES.index("radius_-3mm")]
            original, _ = app.regions.fit_groups(x,d,y,train,val,
                {base:lesion, "expanded2":matrices["expanded2"]}, cfg, ref)
            np.testing.assert_allclose(p[0], original[1])
            y[val] = (y[val]+1)%4
            again, other = fit()
            self.assertEqual(chosen, other)
            np.testing.assert_allclose(p, again)
            self.assertEqual(chosen["radius_-3mm"]["fallback"],len(val))
            for key in ("inner_radius","inner_multi","inner_any"):
                np.testing.assert_array_equal(p[app.NAMES.index(key)],
                                              p[app.NAMES.index(chosen[key]["selected"])])


if __name__ == "__main__":
    unittest.main()
