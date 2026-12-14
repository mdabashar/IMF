"""Resolve cached mean-pooled ViT features by the original image path."""
import os

import numpy as np
import torch


class ImageCache:
    def __init__(self, filename):
        self.features = {}
        with np.load(filename, allow_pickle=False) as data:
            for split in ("train", "dev", "test"):
                if split not in data:
                    continue
                paths, features = data[f"{split}_paths"], data[split]
                if features.shape != (len(paths), 768) or not np.isfinite(features).all():
                    raise ValueError(f"Invalid {split} feature matrix in {filename}")
                for path, feature in zip(paths, features):
                    self.features[self.key(path)] = feature

    @staticmethod
    def key(path):
        return str(path).split("data_image/", 1)[-1].lstrip("/")

    def fill(self, paths, encode):
        missing = list(dict.fromkeys(str(p) for p in paths if self.key(p) not in self.features))
        if missing:
            print(f"Encoding {len(missing)} uncached images once", flush=True)
        for start in range(0, len(missing), 16):
            batch = missing[start:start + 16]
            for path, feature in zip(batch, encode(batch).cpu().numpy()):
                self.features[self.key(path)] = feature

    def batch(self, paths, device):
        return torch.from_numpy(np.stack([self.features[self.key(p)] for p in paths])).to(device)
