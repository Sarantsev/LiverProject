from __future__ import annotations

import math
import random
from collections import Counter

import numpy as np
import torch

from ..models.backbones import build_backbone
from ..models.classifier import LiverTumorClassifier


def load_config(path: str) -> dict:
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 2023) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_weights(labels, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights normalised to mean 1 (near-unit on the balanced MCT-LTDiag)."""
    cnt = Counter(labels)
    w = torch.tensor([1.0 / max(cnt.get(c, 0), 1) for c in range(num_classes)])
    return w / w.sum() * num_classes


def make_scheduler(optimizer, warmup: int, total: int):
    """Linear warm-up then cosine decay, stepped once per epoch."""
    def fn(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(warmup, 1)
        prog = (epoch - warmup) / max(total - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def build_classifier(cfg: dict, device, *, backbone: str | None = None,
                     finetune: str | None = None, mask_source: str | None = None,
                     clinical_dim: int = 0,
                     num_classes: int | None = None) -> LiverTumorClassifier:
    """Our model: pretrained backbone (segvol|merlin) + phase fusion + head.

    mask_source none -> global-average pooling; gt|pred -> masked pooling (the trainer
    supplies the mask). clinical_dim > 0 enables early fusion of the clinical vector.
    """
    ccfg = cfg["classifier"]
    mp = cfg["multiphase"]
    # Must come from the caller: with classifier.class_merge the task has fewer classes
    # than class_names lists, and reading the config here would build the wrong head.
    num_classes = num_classes or ccfg["num_classes"]
    backbone = backbone or ccfg.get("backbone", "segvol")
    mask_source = mask_source or ccfg.get("mask_source", "pred")
    bb = build_backbone(backbone, cfg)
    bcfg = cfg.get(backbone, {})
    # The adaptation mode belongs to the BACKBONE, not to the classifier: DoRA wraps Linear
    # layers and is impossible on a convolutional encoder, so a single global default would
    # silently follow --backbone across incompatible models. Resolution order: explicit
    # argument -> that backbone's config block -> the backbone's own default.
    finetune = finetune or bcfg.get("finetune") or bb.default_finetune
    # Without a mask there is nothing to pool over, so mask_source=none forces GAP whatever
    # the config says; otherwise classifier.pool chooses between mean and [mean, std].
    pool = "gap" if mask_source == "none" else ccfg.get("pool", "masked")
    ft_cfg = dict(bcfg.get("lora", {}))
    ft_cfg["partial_targets"] = bcfg.get("partial_targets")
    bb.set_finetune(finetune, ft_cfg)
    model = LiverTumorClassifier(
        bb, num_classes=num_classes, n_phases=len(mp["phases"]),
        fusion_mode=mp.get("fusion", "diff"), fusion_width=mp.get("fusion_width", 256),
        hidden_dim=ccfg["hidden_dim"],
        dropout=ccfg["dropout"], pool=pool, decoder_dim=ccfg.get("decoder_dim", 0),
        extra_feat_dim=clinical_dim, clinical_hidden=ccfg.get("clinical_hidden", 0),
        head=ccfg.get("head", "concat"),            # absent key = old checkpoint
        fuse_dim=ccfg.get("fuse_dim", 256),
        img_drop=ccfg.get("img_drop", 0.0), clin_drop=ccfg.get("clin_drop", 0.0))
    clin_h = ccfg.get("clinical_hidden", 0)
    clin_desc = f"{clinical_dim}->{clin_h}" if (clinical_dim and clin_h) else str(clinical_dim)
    print(f"classifier: backbone={backbone} classes={num_classes} finetune={finetune} "
          f"mask_source={mask_source} pool={pool} "
          f"clinical={clin_desc} head={ccfg.get('head', 'concat')} "
          f"modality_drop=img{ccfg.get('img_drop', 0.0)}/clin{ccfg.get('clin_drop', 0.0)} "
          f"fusion={mp.get('fusion', 'diff')}")
    return model.to(device)
