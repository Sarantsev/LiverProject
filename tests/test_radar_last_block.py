import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import train_radar_last_block as lb


class LastBlockTest(unittest.TestCase):
    def test_matches_expanded2(self):
        rng = np.random.default_rng(12)
        rand = rng.standard_normal
        h = dict(mean=rand(256), std=np.ones(256), coef=rand((256,4))*.01, bias=rand(4),
                 dmean=rand(768), dstd=np.ones(768)*2, center=rand(768),
                 components=rand((6,768))*.01, phase=rand((6,4)))
        matrices = []
        for key, n in (("local",18), ("expanded",26)):
            h[key+"_mean"] = rand(n)
            h[key+"_std"] = np.ones(n)
            h[key+"_weight"] = rand((n,4))*.01
            matrices.append(rand((3,n)))
        matrices[1][0] = np.nan
        def predict(q):
            portal = q[:,lb.PHASES.index("portal")]
            diff = np.stack([q[:,lb.PHASES.index(p)]-portal for p in lb.spatial.rr.fusion.EXTRA], 1)
            return lb.expanded2.predict_head(h, portal, diff, matrices)
        q, delta = rand((3,4,256)), rand((3,4,256))
        change = np.einsum("bpd,pdc->bc",delta,lb.linear_map(h))
        np.testing.assert_allclose(softmax(np.log(predict(q))+change, axis=1),predict(q+delta))

    def test_backprop(self):
        torch.manual_seed(42)
        block = torch.nn.Sequential(torch.nn.Conv3d(3,4,2,2),torch.nn.BatchNorm3d(4)).eval()
        tail = lb.tokens.LiverTail([4,3,2], dim=8, heads=2).requires_grad_(False)
        records = [dict(grid=torch.randn(3,4,4,4).half(), coarse=torch.arange(8)<=i,
                        middle=torch.arange(64)<4, fine=torch.randn(i+1,2)) for i in range(4)]
        q = lb.encode(block,tail,records,"cpu")
        q.square().mean().backward()
        self.assertGreater(block[0].weight.grad.norm().item(),0)
        self.assertTrue(all(p.grad is None for p in tail.parameters()))
        self.assertEqual(block[1].num_batches_tracked.item(),0)
        for i,r in enumerate(records):
            torch.testing.assert_close(q[i],lb.encode(block,tail,[r],"cpu")[0])


if __name__ == "__main__":
    unittest.main()
