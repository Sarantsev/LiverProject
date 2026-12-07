"""Cache frozen RADAR UNet liver tokens before proj1/2/3, using the pinned LAS inference."""
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from liver_sppvr.models.lora import DoRALinear


def plain(t):
    """Strip MONAI metadata before serializing a cache entry."""
    return t if type(t) is torch.Tensor else t.as_subclass(torch.Tensor)


def prepare_token(path):
    """Read a local scan cache, converting legacy MONAI records once during prepare."""
    def load(p):
        return torch.load(p, map_location="cpu", weights_only=True)

    try:
        record = load(path)
    except pickle.UnpicklingError as exc:
        if "monai.data.meta_tensor.MetaTensor" not in str(exc):
            raise
        # Only the MONAI 1.4 / NumPy 1.x NIfTI metadata in our own cached scans.
        # Keep the default restricted loader for model weights and optimizer state.
        from monai.data import MetaTensor
        from monai.utils.enums import MetaKeys, SpaceKeys, TraceKeys
        numeric = {type(np.dtype(c)) for c in "?bBhHiIlLqQefd"}
        allowed = [MetaTensor, MetaKeys, SpaceKeys, TraceKeys, np.ndarray, np.dtype,
                   np.core.multiarray._reconstruct, np.core.multiarray.scalar, *numeric]
        with torch.serialization.safe_globals(allowed):
            record = load(path)
    scales, query = record["scales"], record["query"]
    if (len(scales) != 3 or query.shape != (256,) or
            any(t.ndim != 2 or t.size(1) != w for t, w in zip(scales, (320, 320, 256)))
            or not sum(map(len, scales))):
        raise ValueError(f"Unexpected RADAR token layout: {path}")
    convert = any(type(t) is not torch.Tensor for t in [query, *scales])
    if convert:
        clean = dict(query=plain(query).clone(), scales=[plain(t).clone() for t in scales])
        tmp = path.with_suffix(f".{os.getpid()}.convert")
        try:
            torch.save(clean, tmp)
            check = load(tmp)
            for new, old in zip([check["query"], *check["scales"]], [query, *scales]):
                if type(new) is not torch.Tensor or new.dtype != old.dtype or not torch.equal(new, plain(old)):
                    raise ValueError(f"Token conversion changed tensor data: {path}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        query = clean["query"]
    return query, convert


class LiverTail(nn.Module):
    """The three pointwise convolutions and one-query attention in RADAR."""
    def __init__(self, widths, dim=256, heads=4):
        super().__init__()
        self.heads = heads
        self.scales = nn.ModuleList(nn.Linear(w, dim) for w in widths)
        self.register_buffer("query", torch.zeros(1, 1, dim))
        self.q, self.k, self.v, self.out = [nn.Linear(dim, dim) for _ in range(4)]

    @classmethod
    @torch.no_grad()
    def from_radar(cls, model):
        convs = [getattr(model.visual_encoder, f"proj{i}") for i in (1, 2, 3)]
        attn = model.attention
        if not attn.batch_first or any(m.kernel_size != (1, 1, 1) for m in convs):
            raise ValueError("Unsupported RADAR architecture")
        tail = cls([m.in_channels for m in convs], attn.embed_dim, attn.num_heads)
        tail.query.copy_(model.query_tokens[model.organs.index("肝")].view(1, 1, -1))
        for linear, conv in zip(tail.scales, convs):
            linear.weight.copy_(conv.weight.flatten(1))
            linear.bias.copy_(conv.bias)
        for layer, w, b in zip((tail.q, tail.k, tail.v), attn.in_proj_weight.chunk(3),
                               attn.in_proj_bias.chunk(3)):
            layer.weight.copy_(w)
            layer.bias.copy_(b)
        tail.out.load_state_dict(attn.out_proj.state_dict())
        return tail.requires_grad_(False)

    def adapt(self, rank):
        # Wrap on CPU before moving to CUDA (DoRALinear creates its A/B on CPU).
        self.requires_grad_(False)
        for i, layer in enumerate(self.scales):
            self.scales[i] = DoRALinear(layer, rank, 2*rank)
        for name in ("q", "k", "v", "out"):
            setattr(self, name, DoRALinear(getattr(self, name), rank, 2*rank))

    def forward(self, scales, mask):
        tokens = torch.cat([layer(t) for layer, t in zip(self.scales, scales)], 1)
        batch, _, dim = tokens.shape

        def heads(t):
            return t.reshape(batch, -1, self.heads, dim//self.heads).transpose(1, 2)

        q = heads(self.q(self.query.expand(batch, -1, -1)))
        pooled = F.scaled_dot_product_attention(q, heads(self.k(tokens)), heads(self.v(tokens)),
                                               attn_mask=mask[:, None, None, :])
        return self.out(pooled.reshape(batch, dim))


def pad(records):
    """Flatten patients and phases, preserving the order of the three scales."""
    scales, masks = [], []
    for group in zip(*records):
        lengths = torch.tensor([len(x) for x in group])
        x = nn.utils.rnn.pad_sequence(group, batch_first=True)
        scales.append(x)
        masks.append(torch.arange(x.shape[1])[None, :] < lengths[:, None])
    return scales, torch.cat(masks, 1)


class Capture:
    """Hooks see a single window at a time. Match captured results by query output, not file order."""
    def __init__(self, model):
        encoder = model.visual_encoder
        self.index = model.organs.index("肝")
        self.query = model.query_tokens[self.index].detach()
        self.pending = {}
        self.records = []
        self.handles = []
        for i in range(3):
            layer = getattr(encoder, f"proj{i+1}")
            self.handles.append(layer.register_forward_pre_hook(
                lambda m, args, i=i: self.pending.update({i: args[0].detach()})))
        self.handles.extend([encoder.register_forward_hook(self.flags),
                             model.attention.register_forward_hook(self.attention)])

    def flags(self, module, args, output):
        self.select = [f[0, self.index] for f in output[-3:]]

    def attention(self, module, args, output):
        if not torch.equal(args[0].reshape(-1), self.query):
            return
        raw = [plain(self.pending[i][0].flatten(1).T[flag].half().cpu())
               for i, flag in enumerate(self.select)]
        if sum(map(len, raw)) != args[1].shape[1] or not sum(map(len, raw)):
            raise ValueError("Liver token layout mismatch")
        self.records.append((output[0].detach().flatten().float().cpu(), raw))

    def take(self, expected):
        for i, (query, tokens) in enumerate(self.records):
            if torch.equal(query, expected):
                self.records.pop(i)
                return tokens
        raise ValueError("Liver output could not be matched to a captured window")

    def close(self):
        for hook in self.handles:
            hook.remove()
        self.pending.clear()


def save_atomic(obj, dest):
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(dest)


def extract(work, jobs, root, shard, shards):
    import nibabel as nib
    folder = work/"damo-radar/RADAR_inference"
    os.environ.update(MODEL_ROOT=str(folder.parent/"ckpt"), CONFIGS_ROOT=str(folder.parent/"ckpt"))
    sys.path.insert(0, str(folder))
    import inference_feat as radar

    jobs = [(p, dest) for p, dest in jobs[shard::shards] if not dest.is_file()]
    print(f"GPU worker {shard}: {len(jobs)} scans pending", flush=True)
    if not jobs and (root/"tail.pt").is_file():
        return
    initial = Path.cwd()
    os.chdir(folder)
    try:
        init = radar.initialize()
        model = init[1]
        tail = LiverTail.from_radar(model).eval()
        if (root/"tail.pt").exists():
            state = torch.load(root/"tail.pt", map_location="cpu", weights_only=True)
            if not all(torch.equal(v, state[k]) for k, v in tail.state_dict().items()):
                raise ValueError("RADAR checkpoint differs from token cache")
        else:
            save_atomic(tail.state_dict(), root/"tail.pt")
        capture = Capture(model)
        las = nib.orientations.axcodes2ornt(("L", "A", "S"))
        try:
            for start in range(0, len(jobs), 8):
                batch = jobs[start:start+8]
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    scans = Path(tmp)/"scans"
                    scans.mkdir()
                    for i, (source, _) in enumerate(batch):
                        img = nib.load(source)
                        orient = nib.orientations.ornt_transform(nib.orientations.io_orientation(img.affine), las)
                        nib.save(img.as_reoriented(orient), scans/f"{i}.nii.gz")
                    radar.inference(init, str(scans), tmp, "dora")
                    records = torch.load(Path(tmp)/"RADAR_organ_feats_dora.pt",
                                         map_location="cpu", weights_only=False)
                    for i, (source, dest) in enumerate(batch):
                        query = torch.as_tensor(records[f"{i}.nii.gz"]["肝"]["query"]).float().flatten()
                        raw = capture.take(query)
                        # Check the fp16 cache against the unmodified RADAR output.
                        scales, mask = pad([raw])
                        replay = tail([t.float() for t in scales], mask)[0]
                        if not torch.isfinite(replay).all() or F.cosine_similarity(replay, query, dim=0) < .9999:
                            raise ValueError(f"RADAR replay check failed: {source}")
                        # Frozen controls also consume the replay from these same fp16 tokens.
                        save_atomic(dict(scales=raw, query=plain(replay).clone()), dest)
                    if capture.records:
                        raise ValueError("Unmatched RADAR liver windows")
                print(f"worker {shard}: {start+len(batch)}/{len(jobs)} cached", flush=True)
        finally:
            capture.close()
    finally:
        os.chdir(initial)
