import itertools
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import radar_oracle_v4 as oracle


class OracleTests(unittest.TestCase):
    def test_optimum(self):
        rng = np.random.default_rng(13)
        y = np.arange(7) % 4
        for _ in range(12):
            reachable = rng.random((7,4)) < .35
            reachable[np.arange(7), (y+1)%4] = True
            best = oracle.optimum(y, reachable)
            self.assertTrue(reachable[np.arange(7), best].all())
            self.assertEqual(sum(best == y), sum(reachable[np.arange(7), y]))
            actual = oracle.metrics(y, best, 4)["macro_f1"]
            expected = max(oracle.metrics(y, np.array(p), 4)["macro_f1"]
                           for p in itertools.product(*map(np.flatnonzero, reachable)))
            self.assertAlmostEqual(actual, expected)

    def test_masks(self):
        self.assertEqual(len(oracle.configurations(np.ones(24, bool))), 65536)
        groups = np.arange(25).reshape(5,5,1)
        row = oracle.v4.v3.summarize(groups.astype(float), groups)
        data = oracle.v4.v3.pack([row], "cpu")
        selected, available = oracle.v4.initial(data)
        context = oracle.v4.v3.union_stats(data, selected)[0].numpy()
        head = [np.zeros(8), np.full(8, 10.), np.zeros((8,4))]
        head[2][0,1] = 10.
        fixed = np.array([.4,.3,.2,.1])
        history = np.array([0,9,18]+[24]*5)
        used = torch.zeros(1,8,dtype=torch.bool)
        for a in history:
            selected, used = oracle.v4.edit(selected, available, used, torch.tensor([a]))
        z = oracle.v4.v3.union_stats(data, selected)[0].numpy()
        agent = torch.tensor(np.log(fixed)+(z-context)/10 @ head[2]).softmax(0).numpy()
        result = oracle.search(row, context, head, fixed, history, agent, "cpu", 1024)
        self.assertEqual(result["count"], 65536)
        self.assertEqual(set(result["witnesses"]), {"0","1"})

    def test_empty(self):
        image = np.zeros((1,1,1))
        row = oracle.v4.v3.summarize(image, np.full(image.shape,-1,int))
        fixed = np.array([.1,.2,.3,.4])
        result = oracle.search(row, None, None, fixed, np.full(8,24), fixed, "cpu", 16)
        self.assertEqual(result, dict(count=1, witnesses={"3":[1]*8}))
