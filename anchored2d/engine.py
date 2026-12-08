"""Construction du modèle/des loaders et boucle d'évaluation partagées par train.py et evaluate.py."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import NuscCached, collate
from .metrics import Confusion
from .model import FusionSegmentor
from .nuscenes import CLASS_NAMES

# Tranches de distance (m, xy dans le repère du LiDAR) : [bas, haut[
RANGE_BINS = (("0-20m", 0.0, 20.0), ("20-40m", 20.0, 40.0), (">40m", 40.0, float("inf")))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_name(cfg: dict) -> str:
    t, m = cfg["train"], cfg["model"]
    if t.get("run_name"):
        return t["run_name"]
    name = f"{m['backbone']}_{m['mode']}"
    if m.get("modality_dropout", 0) > 0:
        name += f"_md{m['modality_dropout']}"
    return f"{name}_s{t['seed']}"


def dino_dim(cfg: dict) -> int:
    with open(Path(cfg["data"]["cache_dir"]) / "meta.json") as f:
        return json.load(f)["dino_dim"]


def build_model(cfg: dict) -> FusionSegmentor:
    m = cfg["model"]
    return FusionSegmentor(len(CLASS_NAMES), dino_dim(cfg), mode=m["mode"], backbone=m["backbone"],
                           dino_proj_dim=m["dino_proj_dim"], drop_path=m["drop_path"],
                           modality_dropout=m["modality_dropout"])


def build_loader(cfg: dict, split: str, train: bool) -> DataLoader:
    d = cfg["data"]
    ds = NuscCached(d["cache_dir"], split, d["grid_size"], train=train, seed=cfg["train"]["seed"])
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"] if train else 1, shuffle=train,
                      num_workers=d["num_workers"], collate_fn=collate, drop_last=train,
                      pin_memory=torch.cuda.is_available(),
                      persistent_workers=d["num_workers"] > 0)


def to_device(batch: dict, device, grid_size: float) -> dict:
    out = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
    out["grid_size"] = grid_size
    return out


@torch.no_grad()
def evaluate(model, loader, device, grid_size: float, drop_cameras: bool = False,
             amp: bool = True, keep_preds: set[int] | None = None) -> dict:
    """mIoU sur tous les points (prédiction du voxel propagée à ses points),
    + séparément sur les points dans / hors du champ des caméras et par tranche de distance."""
    model.eval()
    n = len(CLASS_NAMES)
    conf_all, conf_in, conf_out = Confusion(n), Confusion(n), Confusion(n)
    conf_rng = [Confusion(n) for _ in RANGE_BINS]
    preds, per_sample = {}, {}   # per_sample : matrice de confusion par échantillon (bootstrap)
    per_sample_rng = {}          # (n_bins, n, n) par échantillon
    use_amp = amp and device.type == "cuda"
    for batch in loader:
        b = to_device(batch, device, grid_size)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(b, drop_cameras=drop_cameras)
        pred_vox = logits.argmax(1).cpu().numpy()
        off = [0] + batch["offset"].tolist()
        for j, (inv, gt, fov, rng_, idx) in enumerate(zip(batch["inverse"], batch["label_full"],
                                                          batch["fov_full"], batch["range_full"],
                                                          batch["index"])):
            p = pred_vox[off[j]: off[j + 1]][inv.numpy()]
            g, f, r = gt.numpy(), fov.numpy(), rng_.numpy()
            cs = Confusion(n)
            cs.update(p, g)
            per_sample[int(idx)] = cs.mat
            mats = []
            for k, (_, lo, hi) in enumerate(RANGE_BINS):
                sel = (r >= lo) & (r < hi)
                ck = Confusion(n)
                ck.update(p[sel], g[sel])
                conf_rng[k].mat += ck.mat
                mats.append(ck.mat)
            per_sample_rng[int(idx)] = np.stack(mats)
            conf_all.update(p, g)
            conf_in.update(p[f], g[f])
            conf_out.update(p[~f], g[~f])
            if keep_preds is not None and idx in keep_preds:
                preds[idx] = p.astype(np.uint8)
    iou = conf_all.iou()
    return {
        "miou": conf_all.miou(), "acc": conf_all.accuracy(),
        "miou_in_fov": conf_in.miou(), "miou_out_fov": conf_out.miou(),
        "iou": {c: (None if np.isnan(v) else float(v)) for c, v in zip(CLASS_NAMES, iou)},
        "iou_in_fov": {c: (None if np.isnan(v) else float(v)) for c, v in zip(CLASS_NAMES, conf_in.iou())},
        "iou_out_fov": {c: (None if np.isnan(v) else float(v)) for c, v in zip(CLASS_NAMES, conf_out.iou())},
        "points_in_fov": int(conf_in.mat.sum()), "points_out_fov": int(conf_out.mat.sum()),
        "miou_range": {name: cr.miou() for (name, _, _), cr in zip(RANGE_BINS, conf_rng)},
        "points_range": {name: int(cr.mat.sum()) for (name, _, _), cr in zip(RANGE_BINS, conf_rng)},
        "iou_range": {name: {c: (None if np.isnan(v) else float(v)) for c, v in zip(CLASS_NAMES, cr.iou())}
                      for (name, _, _), cr in zip(RANGE_BINS, conf_rng)},
        "confusion": conf_all.mat.tolist(),
        "preds": preds,
        "per_sample": per_sample,
        "per_sample_range": per_sample_rng,
    }
