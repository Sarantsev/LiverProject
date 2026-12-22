import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import train_radar_rl_v4 as rl


class EditTests(unittest.TestCase):
    def test_shrink_expand_stop(self):
        available = torch.ones(4, 24, dtype=torch.bool)
        selected = available.clone()
        selected[:, 8:] = False
        changed, used = rl.edit(selected, available, torch.zeros_like(selected[:, :8]),
                                torch.tensor([0, 8, 16, 24]))
        self.assertEqual(changed.sum(1).tolist(), [7, 9, 10, 8])
        self.assertFalse(rl.choices(available, used)[:3, ::8].any())

    def test_training_resume(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(5)
        ids = np.arange(60)
        folds, y = ids % 5, ids % 4
        classes = ["HCC", "ICC", "Metastasis", "HH"]
        cfg = dict(C=.1, rank=5, phase_l2=.1, local_l2=.1, expanded_l2=.01)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root/"rl_patches_v3"
            (src/"cache").mkdir(parents=True)
            (src/"protocol.json").write_text("{}")
            lesion = rng.normal(size=(60, 18))
            lesion[0] = np.nan
            stats = []
            for i in ids:
                group = rng.integers(0, 25, (10, 10, 10))
                if i == 0:
                    group.fill(-1)
                image = rng.normal(size=group.shape).astype(np.float32)
                np.savez(src/"cache"/f"{i}.npz", **rl.v3.summarize(image, group))
                stats.append(rl.spatial.regions.stats(image, (group>=0) & (group<=8)))
            matrices = [lesion, np.column_stack([lesion, stats])]
            ref = np.full((60, 4), .25)
            for f in range(5):
                test = ids[folds == f]
                np.savez(src/f"fold{f}.npz", test=test, pred=np.stack([ref[test]]*4))
            args = SimpleNamespace(work=root, out=root/"v4", device="cpu", epochs=2, seed=42)
            inputs = (ids, {}, ids, classes, folds, y, rng.normal(size=(60, 10)),
                      rng.normal(size=(60, 3, 10)), matrices, [cfg]*5, ref)
            with patch.object(rl.spatial, "inputs", return_value=inputs):
                rl.run(args)
                with patch.object(rl, "fit_fold", side_effect=AssertionError):
                    rl.run(args)
            with np.load(args.out/"fold0.npz") as saved:
                np.testing.assert_allclose(saved["pred"][:,0], np.stack([saved["pred"][0,0]]*3))
                self.assertIn("expanded_weight", saved.files)
                for row in saved["history"]:
                    sectors = row[row != rl.STOP] % 8
                    self.assertEqual(len(set(sectors)), len(sectors))


if __name__ == "__main__":
    unittest.main()
