"""Per-classifier-fold vectors from a frozen segmentation decoder."""
from pathlib import Path
import hashlib

import numpy as np


def load_decoder_features(directory, fold, train_ids, val_ids, mask_csv):
    path = Path(directory) / f"fold{fold}.npz"
    with np.load(path, allow_pickle=False) as saved:
        ids = saved["patient_ids"].tolist()
        values = saved["features"]
        if (int(saved["fold"]) != fold or set(saved["val_ids"].tolist()) != set(val_ids)
                or set(ids) != set(train_ids) | set(val_ids) or len(set(ids)) != len(ids)):
            raise ValueError(f"{path}: classifier and segmentation splits differ")
        if saved["mask_sha"].item() != hashlib.sha256(Path(mask_csv).read_bytes()).hexdigest():
            raise ValueError(f"{path}: predicted mask manifest differs from extraction")
        if (values.ndim != 2 or values.shape[0] != len(ids) or not values.shape[1]
                or not np.isfinite(values).all()):
            raise ValueError(f"{path}: invalid decoder features")
        return dict(zip(ids, values))
