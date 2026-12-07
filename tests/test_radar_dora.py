"""Small CPU tests for the RADAR liver tail and paired training loop."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
import json
import pickle

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_radar_dora as train
from radar_dora_tokens import Capture, LiverTail, pad


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        for i, width in enumerate([320, 320, 256]):
            setattr(self, f"proj{i+1}", nn.Conv3d(width, 256, 1))

    def forward(self, x):
        vec = [getattr(self, f"proj{i+1}")(t).flatten(2).transpose(1, 2) for i, t in enumerate(x)]
        flags = [torch.ones(1, 2, t.shape[1], dtype=torch.bool) for t in vec]
        flags[0][0, 1, 0] = False
        return None, None, *vec, *flags


class FakeRadar(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = Encoder()
        self.organs = ["other", "肝"]
        self.query_tokens = nn.Parameter(torch.randn(2, 256))
        self.attention = nn.MultiheadAttention(256, 4, batch_first=True, dropout=.1)

    @torch.inference_mode()
    def scan(self, length):
        x = [torch.randn(1, w, 1, 1, length) for w in (320, 320, 256)]
        out = self.visual_encoder(x)
        for i in (0, 1):
            kv = torch.cat([v[0, mask[0, i]] for v, mask in zip(out[2:5], out[5:])])[None]
            query = self.query_tokens[i][None, None]
            result = self.attention(query, kv, kv)[0]
        return result.flatten()


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_recover_failed_prepare_with_monai_cache(self):
        from monai.data import MetaTensor
        from monai.utils.enums import TraceKeys
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root/"out"
            out.mkdir()
            spec = dict(seed=42, digest="new")
            (out/"protocol.json").write_text(json.dumps(dict(spec, digest="old")))
            def meta(t):
                return MetaTensor(t, meta={"dim": np.array([1, 2], dtype=np.int16)},
                                  applied_operations=[{TraceKeys.CLASS_NAME: "Resize"}])
            scales = [torch.randn(3, w).half() for w in (320, 320, 256)]
            query = torch.randn(256)
            paths = [root/f"{i}.pt" for i in range(4)]
            for p in paths:
                torch.save(dict(scales=list(map(meta, scales)), query=meta(query)), p)
            with self.assertRaises(pickle.UnpicklingError):
                train.read(paths[0])
            train.prepare_queries([paths], out, spec)
            self.assertEqual(json.loads((out/"protocol.json").read_text()), spec)
            self.assertTrue(torch.equal(train.read(out/"queries.pt"), query.expand(1, 4, 256)))
            for p in paths:
                clean = train.read(p)
                self.assertIs(type(clean["query"]), torch.Tensor)
                for new, old in zip(clean["scales"], scales):
                    self.assertIs(type(new), torch.Tensor)
                    self.assertTrue(torch.equal(new, old))
                self.assertFalse(train.prepare_token(p)[1])
            with self.assertRaises(ValueError):
                train.prepare_queries([paths], out, dict(spec, digest="other"))

    def test_unknown_pickle_not_retried_unrestricted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"unknown.pt"
            torch.save(dict(query=Path("unexpected")), p)
            original = p.read_bytes()
            with self.assertRaises(pickle.UnpicklingError):
                train.prepare_token(p)
            self.assertEqual(p.read_bytes(), original)

    def test_attention_capture_initialization_and_gradients(self):
        radar = FakeRadar().eval()
        hook = Capture(radar)
        expected = [radar.scan(n) for n in (3, 7)]
        hook.close()
        seqs = [hook.take(q) for q in reversed(expected)]
        self.assertEqual(len(hook.records), 0)
        scales, mask = pad(seqs)
        tail = LiverTail.from_radar(radar)
        inputs = [s.float() for s in scales]
        frozen = tail(inputs, mask)
        torch.testing.assert_close(frozen, torch.stack(expected[::-1]), atol=.00025, rtol=.002)
        tail.adapt(8)
        adapted = tail(inputs, mask)
        torch.testing.assert_close(frozen, adapted, atol=1e-6, rtol=1e-5)
        adapted.square().mean().backward()
        for layer in [*tail.scales, tail.q, tail.k, tail.v, tail.out]:
            self.assertIsNone(layer.base.weight.grad)
            self.assertGreater(layer.lora_B.grad.norm().item(), 0.)
            self.assertGreater(layer.magnitude.grad.norm().item(), 0.)

    def test_sampler(self):
        y = np.arange(42) % 4
        for idx in train.batches(np.arange(35), y, 8, 1):
            self.assertEqual(len(set(idx)), 8)
            self.assertTrue((idx < 35).all())
            np.testing.assert_array_equal(np.bincount(y[idx]), [2]*4)

    def test_training_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            args = SimpleNamespace(seed=42, epochs=1, rank=4, batch=8, lr=.001,
                                   adapter_lr=.0001, supcon=.2)
            tail = LiverTail([320, 320, 256])
            tail.query.normal_()
            paths = []
            for i in range(20):
                paths.append([])
                for j in range(4):
                    path = d/f"{i}-{j}.pt"
                    paths[-1].append(path)
                    torch.save(dict(scales=[torch.randn(2, w).half() for w in (320,320,256)]), path)
            queries = torch.randn(20, 4, 256)
            y = np.arange(20) % 4
            def fit(mode, dest):
                dest.mkdir(exist_ok=True)
                train.fit(args, paths, queries, y, np.arange(16), np.arange(16,20), mode,
                          0, tail.state_dict(), dest, torch.device("cpu"))
                return train.read(dest/"oof.pt")["probs"]
            for mode in train.MODES:
                pred = fit(mode, d/mode)
                torch.testing.assert_close(pred.sum(-1), torch.ones(4))
            args.epochs = 2
            resumed = fit("dora_supcon", d/"dora_supcon")
            fresh = fit("dora_supcon", d/"fresh")
            torch.testing.assert_close(resumed, fresh)


if __name__ == "__main__":
    unittest.main()
