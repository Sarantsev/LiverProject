"""CPU round trip for Expanded2. Replace only CUDA encoders and training data access."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import json

import nibabel as nib
import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import expanded2 as app
import train_radar_spatial as spatial


class Expanded2Test(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(10)
        ids = np.arange(60)
        y, folds = ids % 4, ids % 5
        portal = rng.normal(size=(60, 256))
        diff = rng.normal(size=(60, 3, 256))
        matrices = [rng.normal(size=(60, n)) for n in (18, 26)]
        matrices[1][:4] = np.nan
        matrices[0][:2] = np.nan
        cfg = dict(C=.1, rank=5, phase_l2=.1, local_l2=.1, expanded_l2=.01)
        ref = np.empty((60, 4))
        for f in app.FOLDS:
            _, scores = spatial.base_logits(portal, diff, matrices, cfg, y, ids[folds != f])
            ref[folds == f] = softmax(scores[folds == f], axis=1)
        classes = ["HCC", "ICC", "Metastasis", "HH"]
        inputs = ([], {}, ids, classes, folds, y, portal, diff, matrices, [cfg]*5, ref)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(work=root, bundle=root/"bundle", segmenter=root,
                                   case=root, output=root/"result", nn_env=root)
            for name in ("plans.json", "dataset.json"):
                (root/name).write_text("{}")
            for f in app.FOLDS:
                fold = root/f"fold_{f}"
                fold.mkdir()
                (fold/"checkpoint_final.pth").touch()
            with patch.object(spatial, "inputs", return_value=inputs):
                app.export(args)
            volume = np.zeros((12, 12, 6), dtype=np.float32)
            for phase in app.radar.PHASES:
                nib.save(nib.Nifti1Image(volume, np.eye(4)), root/(phase+".nii.gz"))

            def segment(command, **kwargs):
                out = Path(command[command.index("-o")+1])
                out.mkdir()
                mask = volume.copy()
                if command[command.index("-f")+1] != "0":
                    mask[2:6, 3:6, 2:4] = 1
                nib.save(nib.Nifti1Image(mask, np.eye(4)), out/"case.nii.gz")

            def extract(paths, work):
                (work/"features").mkdir()
                for name, path in paths.loc["case"].items():
                    np.save(app.radar.cache_path(work, "case", name, path), rng.normal(size=256))

            with patch.object(app.subprocess, "run", segment), patch.object(app.radar, "extract", extract):
                app.predict(args)
            result = json.loads((args.output/"prediction.json").read_text())
            self.assertEqual(result["mask_status"], ["empty"]+["ok"]*4)
            np.testing.assert_allclose(list(result["probabilities"].values()),
                                       np.mean(result["fold_probabilities"], axis=0))
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1)


if __name__ == "__main__":
    unittest.main()
