"""Dataset sur le cache : augmentation, échantillonnage DINOv2 par point, voxelisation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def sample_point_features(fmap: torch.Tensor, cam_idx: np.ndarray, uv: np.ndarray) -> torch.Tensor:
    """Features DINOv2 bilinéaires pour chaque point. Zéros pour les points hors champ.
    fmap (n_cam, C, h, w) ; cam_idx (N,) ; uv (N, 2) dans [-1, 1]."""
    n, c = len(cam_idx), fmap.shape[1]
    out = torch.zeros(n, c, dtype=torch.float32)
    uv_t = torch.from_numpy(uv.astype(np.float32))
    for ci in range(fmap.shape[0]):
        sel = np.nonzero(cam_idx == ci)[0]
        if len(sel) == 0:
            continue
        grid = uv_t[sel].view(1, 1, -1, 2)
        f = F.grid_sample(fmap[ci: ci + 1].float(), grid, mode="bilinear", align_corners=False)
        out[torch.from_numpy(sel)] = f[0, :, 0].T
    return out


def voxelize(coord: np.ndarray, grid_size: float, random_pick: bool, rng: np.random.Generator):
    """Un point par voxel. Retourne (index des points gardés, grid_coord (M, 3) int, inverse (N,))."""
    cells = np.floor(coord / grid_size).astype(np.int64)
    cells -= cells.min(0)
    dims = cells.max(0) + 1
    key = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    order = rng.permutation(len(key)) if random_pick else np.arange(len(key))
    _, first, inverse = np.unique(key[order], return_index=True, return_inverse=True)
    keep = order[first]
    inv = np.empty(len(key), dtype=np.int64)
    inv[order] = inverse.reshape(-1)
    return keep, cells[keep], inv


class NuscCached(Dataset):
    def __init__(self, cache_dir: str | Path, split: str, grid_size: float = 0.05,
                 train: bool = True, seed: int = 0):
        self.root = Path(cache_dir)
        with open(self.root / f"index_{split}.json") as f:
            self.index = json.load(f)
        if not self.index:
            raise RuntimeError(f"index_{split}.json est vide : lance d'abord tools/preprocess.py")
        self.grid_size, self.train = grid_size, train
        self.seed = seed
        self._rng = None   # créé paresseusement dans chaque worker (voir _train_rng)

    def _train_rng(self) -> np.random.Generator:
        """Générateur d'augmentation reproductible : graine = graine torch du worker (dérivée de
        train.seed par le DataLoader), qui avance d'un tirage à l'autre — donc des augmentations
        différentes à chaque epoch, mais identiques d'une exécution à l'autre pour une même seed."""
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2 ** 63)
        return self._rng

    def __len__(self):
        return len(self.index)

    def load_raw(self, i: int) -> dict:
        d = np.load(self.root / self.index[i]["file"])
        return {k: d[k] for k in d.files}

    def __getitem__(self, i: int) -> dict:
        raw = self.load_raw(i)
        rng = self._train_rng() if self.train else np.random.default_rng(self.seed * 100003 + i)
        coord = raw["coord"].astype(np.float32)
        strength = (raw["strength"].astype(np.float32) / 255.0)[:, None]
        label = raw["label"].astype(np.int64)
        cam_idx = raw["cam_idx"].astype(np.int64)
        fov = (cam_idx >= 0).astype(np.float32)[:, None]
        dino = sample_point_features(torch.from_numpy(raw["fmap"]), cam_idx, raw["uv"])

        if self.train:  # augmentations géométriques (les features DINOv2 restent attachées aux points)
            theta = rng.uniform(-np.pi, np.pi)
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            coord = coord @ rot.T
            coord *= rng.uniform(0.9, 1.1)
            if rng.random() < 0.5:
                coord[:, 0] *= -1
            if rng.random() < 0.5:
                coord[:, 1] *= -1
            coord += np.clip(rng.normal(0, 0.01, coord.shape), -0.05, 0.05).astype(np.float32)

        keep, grid_coord, inverse = voxelize(coord, self.grid_size, self.train, rng)
        keep_t = torch.from_numpy(keep)
        sample = {
            "coord": torch.from_numpy(coord[keep]),
            "grid_coord": torch.from_numpy(grid_coord).int(),
            "strength": torch.from_numpy(strength[keep]),
            "dino": dino[keep_t],
            "fov": torch.from_numpy(fov[keep]),
            "label": torch.from_numpy(label[keep]),
        }
        if not self.train:  # pour évaluer sur TOUS les points du nuage
            sample["inverse"] = torch.from_numpy(inverse)
            sample["label_full"] = torch.from_numpy(label)
            sample["fov_full"] = torch.from_numpy(fov[:, 0] > 0)
            # distance xy dans le repère du LiDAR (pas d'augmentation en val : coord = repère capteur)
            sample["range_full"] = torch.from_numpy(np.linalg.norm(coord[:, :2], axis=1))
            sample["index"] = i
        return sample


def collate(batch: list[dict]) -> dict:
    out = {}
    for k in ("coord", "grid_coord", "strength", "dino", "fov", "label"):
        out[k] = torch.cat([b[k] for b in batch])
    out["offset"] = torch.tensor([len(b["coord"]) for b in batch]).cumsum(0)
    if "inverse" in batch[0]:
        for k in ("inverse", "label_full", "fov_full", "range_full", "index"):
            out[k] = [b[k] for b in batch]
    return out
