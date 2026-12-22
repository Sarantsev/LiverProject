import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import train_radar_rl_v3 as rl
from train_radar_regions import stats


class UnionTest(unittest.TestCase):
    def test_incremental_union(self):
        rng = np.random.default_rng(91)
        image = rng.normal(10, 70, (20, 17, 6)).astype(np.float32)
        group = rng.integers(-1, 25, image.shape)
        data = rl.pack([rl.summarize(image, group)], "cpu")
        opened = torch.zeros(1, 24, dtype=torch.bool)
        roi = group == 0
        for action in rng.permutation(24):
            opened[0, action] = True
            roi |= group == action+1
            np.testing.assert_allclose(rl.union_stats(data, opened)[0], stats(image, roi),
                                       rtol=1e-6, atol=1e-6)

    def test_screen(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(out=root/"results", seed=5, device="cpu", epochs=3)
            ids = np.arange(60)
            folds, y = ids%5, ids%4
            data = (rng.normal(size=(60, 12)), rng.normal(size=(60, 3, 12)),
                    [rng.normal(size=(60, n)) for n in (18, 26)])
            cfg = dict(C=.1, rank=5, phase_l2=.1, local_l2=.1, expanded_l2=.01)
            tasks = []
            for i in ids:
                mask = np.zeros((32, 32, 14), np.uint8)
                if i:
                    mask[9:23, 9:23, 5:9] = 1
                else:
                    for matrix in data[2]:
                        matrix[i] = np.nan
                image = rng.normal(50, 40, size=mask.shape).round()
                paths = root/f"ct{i}.nii", root/f"mask{i}.nii"
                for arr, path in zip((image, mask), paths):
                    nib.save(nib.Nifti1Image(arr, np.diag([1, 1, 5, 1])), path)
                data[2][1][i] = rl.expanded2.local_inputs(*paths)[0][1][0]
                data[2][0][i] = data[2][1][i,:18]
                tasks.append((*paths, None))
            ref = np.empty((60, 4))
            for f in range(5):
                _, expanded = rl.spatial.base_logits(*data, cfg, y, ids[folds != f])
                ref[folds == f] = rl.local.softmax(expanded[folds == f], axis=1)
            inputs = (tasks, {}, ids, ["HCC","ICC","Metastasis","HH"], folds, y, *data, [cfg]*5, ref)
            with patch.object(rl.spatial, "inputs", return_value=inputs):
                rl.run(args)
                summary = (args.out/"summary.csv").read_bytes()
                with patch.object(rl, "fit_fold", side_effect=AssertionError):
                    rl.run(args)
                self.assertEqual(summary, (args.out/"summary.csv").read_bytes())
            actions = pd.read_csv(args.out/"actions.csv")
            self.assertEqual(actions.opened.iloc[0], 0)
            self.assertTrue(actions.opened.iloc[1:].between(2, 8).all())
            self.assertTrue((args.out/"rl_v3"/"per_patient.csv").exists())
            for record in actions.actions:
                order = rl.json.loads(record)
                for step, action in enumerate(order):
                    if action >= 8:
                        self.assertIn(action-8, order[:step])
            self.assertTrue((actions.available.iloc[1:] == 24).all())


if __name__ == "__main__":
    unittest.main()
