import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import train_radar_expanded3 as app


class DynamicsTests(unittest.TestCase):
    def test_relative_hu_and_anisotropy(self):
        lesion = np.zeros((13,13,3), bool)
        lesion[2:11,2:11,1] = True
        images = {}
        for i, phase in enumerate(app.PHASES):
            v = np.full(lesion.shape, 40.+i*20)
            v[lesion] += 3*i
            v[4:9,4:9,1] -= i
            images[phase] = v
        row = app.describe(images, lesion, ~lesion, (1,1,5))
        self.assertEqual(row["center_voxels"], 25)
        self.assertEqual([row[k] for k in app.DYNAMIC], [0,3,6,9,3,3,3])
        self.assertEqual([row[k] for k in app.SPATIAL], [0,1,2,3,1,1,1])

    def test_tiny(self):
        lesion = np.zeros((5,5,5), bool)
        lesion[2,2,2] = True
        row = app.describe(dict.fromkeys(app.PHASES, lesion.astype(float)), lesion, ~lesion, (1,1,1))
        self.assertFalse(row["split"])
        self.assertFalse(set(row).intersection(app.SPATIAL))
        self.assertEqual(row["contrast_portal"], 1)

    def test_reference_excludes_satellites(self):
        lesion = np.zeros((17,17,17), bool)
        lesion[6:10,6:10,6:10] = True
        lesion[13,8,8] = True
        organ = np.ones_like(lesion)
        organ[:3] = False
        crop, _, ref = app.context.reference_region(lesion, organ, (1,1,1))
        self.assertFalse((ref & (lesion | ~organ)[crop]).any())
