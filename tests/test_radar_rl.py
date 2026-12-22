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
import train_radar_rl as rl


class PatchTest(unittest.TestCase):
    def test_hidden_and_budget(self):
        net = rl.ActorCritic()
        x = torch.randn(3, 24, 6)
        base = torch.randn(3, 4)
        good = torch.arange(24)[None] < torch.tensor([[0], [3], [24]])
        visible = torch.zeros_like(good)
        a = net(base, base, x, visible, good)
        b = net(base, base, x+30, visible, good)
        torch.testing.assert_close(a[0], b[0])
        with torch.no_grad():
            net.actor.bias[-1] = -100
            pred, actions = rl.rollout(net, (base, x, torch.randn(3, 24, 4), good))
        torch.testing.assert_close(pred[0], base[0].softmax(0))
        for row, n in zip(actions, [0, 3, 8]):
            self.assertEqual(len(set(row[:n].tolist())), n)
            self.assertTrue((row[n:] == rl.STOP).all())

    def test_stop_bias_and_exhaustion(self):
        net = rl.ActorCritic()
        available = torch.arange(24)[None] < torch.tensor([[0], [1], [2], [24]])
        env = torch.zeros(4, 4), torch.zeros(4, 24, 6), torch.zeros(4, 24, 4), available
        with torch.no_grad():
            net.actor.bias[-1] = 100
            _, actions = rl.rollout(net, env)
        self.assertEqual((actions != rl.STOP).sum(1).tolist(), [0, 1, 2, 2])
        for row in actions[2:]:
            self.assertNotEqual(row[0].item(), row[1].item())
        loss = rl.rollout(net, env, torch.arange(4))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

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
                image = rng.normal(size=mask.shape)
                paths = root/f"ct{i}.nii", root/f"mask{i}.nii"
                for arr, path in zip((image, mask), paths):
                    nib.save(nib.Nifti1Image(arr, np.diag([1, 1, 5, 1])), path)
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
            self.assertTrue((args.out/"random_8"/"per_patient.csv").exists())
            self.assertTrue((actions.available.iloc[1:] == 24).all())


if __name__ == "__main__":
    unittest.main()
