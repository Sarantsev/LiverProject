import contextlib
import io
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
from scipy.special import softmax
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_radar_mil as mil


def fixture(root):
    rng = np.random.default_rng(7)
    n = 60
    ids = np.arange(n)
    folds, y = ids % 5, ids % 4
    portal, diff = rng.normal(size=(n, 16)), rng.normal(size=(n, 3, 16))
    affine = np.diag([1., 1., 5., 1.])
    tasks, lesion, bags = [], [], []
    for i in ids:
        image, mask = root/f"image{i}.nii.gz", root/f"mask{i}.nii.gz"
        raw = np.zeros((24, 24, 10), dtype=np.uint8)
        if i:
            raw[1:9, 1:9, 1:7] = 1
        if i % 3:
            raw[12:18, 1:7, 1:2+i%7] = 1
            raw[21, 21, 1] = 1
        ct = rng.normal(50, 15, raw.shape).astype("f")
        nib.save(nib.Nifti1Image(ct, affine), image)
        nib.save(nib.Nifti1Image(raw, affine), mask)
        tasks.append((image, mask, None))
        lesion.append(mil.spatial.local.radiomics(image, mask))
        bags.append(mil.extract(image, mask))
    matrices = [np.stack(lesion), np.column_stack((lesion, rng.normal(size=(n, 8))))]
    settings = [dict(C=.1, rank=4, phase_l2=.1, local_l2=.1, expanded_l2=.1)]*5
    ref = np.empty((n, 4))
    for f in range(5):
        _, expanded = mil.spatial.base_logits(portal, diff, matrices, settings[f], y, ids[folds!=f])
        ref[folds==f] = softmax(expanded[folds==f], axis=1)
    classes = ["HCC", "ICC", "Metastasis", "HH"]
    return (tasks, {}, ids, classes, folds, y, portal, diff, matrices, settings, ref), bags


class MILTests(unittest.TestCase):
    def test_components_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            image, mask = Path(tmp)/"i.nii", Path(tmp)/"m.nii"
            affine = np.diag([1., 2., 5., 1.])
            ct = np.arange(1000, dtype=np.float32).reshape(10,10,10)
            nib.save(nib.Nifti1Image(ct, affine), image)
            m = np.zeros(ct.shape, np.uint8)
            def write():
                nib.save(nib.Nifti1Image(m, affine), mask)
            write()
            self.assertEqual(mil.extract(image, mask).shape, (0,len(mil.FIELDS)))
            m[0,0,0] = m[1,1,1] = m[8,8,8] = 1
            write()
            bag = mil.extract(image,mask)
            np.testing.assert_allclose(bag[:,0], [.02,.01])
            self.assertAlmostEqual(bag[1,4], np.linalg.norm([7.5,15,37.5]))
            self.assertEqual(len(mil.filter_bag(bag, 1.)),1)
            self.assertEqual(len(mil.filter_bag(bag, .01)),2)
            m[5,5,5] = 2
            write()
            with self.assertRaises(ValueError):
                mil.extract(image,mask)
            nib.save(nib.Nifti1Image(m,np.eye(4)),mask)
            with self.assertRaises(ValueError):
                mil.extract(image,mask)

    def test_pooling(self):
        bag = np.zeros((2,len(mil.FIELDS)))
        bag[:,0] = [3.,1.]
        bag[:,5] = [80,40]
        self.assertEqual(mil.pool(bag,"mean_pool")[5],60)
        self.assertEqual(mil.pool(bag,"volume_pool")[5],70)
        self.assertEqual(mil.pool(bag,"max_pool")[5],80)
        self.assertEqual(mil.describe(bag)[3],.75)

    def test_attention_padding_and_order(self):
        for gated in [False,True]:
            net = mil.Attention(gated)
            torch.nn.init.normal_(net.output.weight)
            x = torch.randn(2,3,len(mil.FIELDS))
            mask = torch.tensor([[True,True,False],[True,True,True]])
            pred, w = net(x,mask)
            self.assertEqual(w[0,2].item(),0)
            torch.testing.assert_close(w.sum(1), torch.ones(2))
            order = [2,0,1]
            perm, weights = net(x[:,order],mask[:,order])
            torch.testing.assert_close(pred,perm)
            torch.testing.assert_close(w[:,order],weights)
            pred.square().sum().backward()
            self.assertGreater(net.score.weight.grad.norm().item(),0)

    def test_nested_oof_resume_and_holdout(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data,bags = fixture(root)
            _,_,ids,classes,folds,y,portal,diff,matrices,settings,ref = data
            out = root/"results"
            args = SimpleNamespace(out=out,device="cpu",seed=42,epochs=2)
            with patch.object(mil.spatial,"inputs",return_value=data):
                mil.run(args)
                with patch.object(mil,"extract",side_effect=AssertionError), \
                     patch.object(mil,"fold",side_effect=AssertionError):
                    mil.run(args)
            summary = pd.read_csv(out/"summary.csv").set_index("model")
            self.assertEqual(list(summary.index),list(mil.NAMES))
            for name in mil.NAMES:
                frame = pd.read_csv(out/name/"per_patient.csv")
                np.testing.assert_array_equal(frame.patient_id,ids)
                self.assertAlmostEqual(f1_score(frame.true,frame.pred,average="macro"),
                                       summary.loc[name,"macro_f1"])
                p = frame[["p_"+label for label in classes]].to_numpy()
                np.testing.assert_allclose(p.sum(1),1)
                np.testing.assert_allclose(p[0],ref[0])
                if name=="expanded2_mil":
                    np.testing.assert_allclose(p[::3],ref[::3])
            weights = pd.read_csv(out/"attention_weights.csv")
            np.testing.assert_allclose(weights.groupby(["model","patient_id"]).weight.sum(),1,atol=1e-6)
            grid = pd.read_csv(out/"thresholds.csv")
            self.assertEqual(len(grid),5*7*4)
            self.assertTrue((grid.groupby(["fold","model"]).selected.sum()==1).all())
            val, train = ids[folds==0], ids[folds!=0]
            y2 = y.copy()
            y2[val] = (y2[val]+1)%4
            p,choices,_ = mil.fold(0, train,val,bags,portal,diff,matrices,settings[0],y2,ref[val],args)
            with np.load(out/"fold0.npz",allow_pickle=False) as saved:
                np.testing.assert_allclose(saved["p"],p)
                self.assertEqual(str(saved["choices"]),mil.json.dumps(choices))


if __name__ == "__main__":
    unittest.main()
