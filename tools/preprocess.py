"""Étape 1 — prétraitement : pour chaque échantillon nuScenes (train + val)
  * nuage LiDAR + labels lidarseg (16 classes),
  * cartes de features DINOv2 des 6 caméras (float16),
  * pour chaque point : caméra choisie (-1 si hors champ) et coordonnées image normalisées.

Les features par point sont échantillonnées à la volée dans le Dataset (bilinéaire), ce qui garde
le cache petit (~8 Mo/échantillon avec ViT-S/14).

Usage :
  python tools/preprocess.py --set data.nusc_root=/data/nuscenes
"""
from __future__ import annotations

import fcntl
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchored2d.config import base_parser, load_config  # noqa: E402
from anchored2d.dino import DinoExtractor  # noqa: E402
from anchored2d.nuscenes import NuScenesLite, project_to_camera, visible_from_camera  # noqa: E402


def main():
    p = base_parser("Prétraitement nuScenes + DINOv2")
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--limit", type=int, default=0, help="nb max d'échantillons par split (debug)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    dcfg, ccfg = cfg["data"], cfg["dino"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    occ = dcfg.get("occlusion", {"enabled": False})
    H, W = ccfg["image_h"], ccfg["image_w"]
    out_dir = Path(dcfg["cache_dir"])
    # Un cache produit avec d'autres réglages serait réutilisé en silence : on refuse.
    split_file = dcfg.get("split_file")
    splits = json.loads(Path(split_file).read_text()) if split_file else None
    settings = {"dino_model": ccfg["model"], "dino_backend": ccfg["backend"], "image_hw": [H, W],
                "version": dcfg["version"], "nusc_root": str(dcfg["nusc_root"]), "occlusion": occ}
    if splits:
        settings["splits"] = {k: splits[k] for k in ("train", "val")}
    # Un seul prétraitement à la fois par cache (ex. pré-remplissage + pipeline) : le second attend,
    # puis saute les échantillons déjà écrits.
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_f = open(out_dir / ".preprocess.lock", "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[preprocess] un autre prétraitement écrit dans {out_dir} : j'attends qu'il finisse…", flush=True)
        fcntl.flock(lock_f, fcntl.LOCK_EX)
    meta_f = out_dir / "meta.json"
    if meta_f.exists() and not args.overwrite:
        old = json.loads(meta_f.read_text())
        diff = {k: (old.get(k), v) for k, v in settings.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"[preprocess] le cache {out_dir} a été fait avec d'autres réglages {diff} : "
                             f"relance avec --overwrite ou change data.cache_dir")
    nusc = NuScenesLite(dcfg["nusc_root"], dcfg["version"], settings.get("splits"))
    if splits:
        overlap = set(splits["train"]) & set(splits["val"])
        if overlap:
            raise SystemExit(f"[preprocess] scènes à la fois en train et en val : {sorted(overlap)}")
    dino = DinoExtractor(ccfg["backend"], ccfg["model"], H, W, device)
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    print(f"[preprocess] DINOv2={ccfg['model']} ({ccfg['backend']}) dim={dino.dim} "
          f"map={dino.h}x{dino.w} device={device} occlusion={occ}")

    for split in args.splits:
        tokens = nusc.split_samples(split)
        if args.limit:
            tokens = tokens[: args.limit]
        index, t0, fov_ratio, occ_ratio = [], time.time(), [], []
        for tok in tqdm(tokens, desc=split):
            info = nusc.info(tok)
            path = out_dir / "samples" / f"{tok}.npz"
            entry = {"token": tok, "scene": info.scene, "file": str(path.relative_to(out_dir)),
                     "cams": [c.name for c in info.cams],
                     "images": [str(c.path) for c in info.cams]}
            index.append(entry)
            if path.exists() and not args.overwrite:
                continue
            pts = nusc.load_points(info)
            labels = nusc.load_labels(info)
            assert len(labels) == len(pts), "labels lidarseg et nuage de tailles différentes"

            # --- projection : on garde, pour chaque point, la caméra où il est le plus central
            n = len(pts)
            best_margin = np.full(n, -np.inf)
            cam_idx = np.full(n, -1, dtype=np.int8)
            uv = np.zeros((n, 2), dtype=np.float32)
            in_frustum = np.zeros(n, dtype=bool)
            for ci, cam in enumerate(info.cams):
                u, v, m, depth = project_to_camera(pts[:, :3], info, cam)
                in_frustum |= m
                if occ.get("enabled", False):
                    m = visible_from_camera(u, v, depth, m, cam.width, cam.height,
                                            occ.get("bin_px", 8), occ.get("rel_tol", 0.10),
                                            occ.get("abs_tol", 0.5))
                margin = np.minimum.reduce([u, cam.width - u, v, cam.height - v])
                better = m & (margin > best_margin)
                best_margin[better] = margin[better]
                cam_idx[better] = ci
                # normalisation pour grid_sample(align_corners=False)
                uv[better, 0] = (2 * u[better] + 1) / cam.width - 1
                uv[better, 1] = (2 * v[better] + 1) / cam.height - 1
            fov_ratio.append(float((cam_idx >= 0).mean()))
            occ_ratio.append(float((in_frustum & (cam_idx < 0)).sum() / max(in_frustum.sum(), 1)))

            # --- features DINOv2 des caméras
            imgs = [np.asarray(Image.open(c.path).convert("RGB").resize((W, H), Image.BILINEAR))
                    for c in info.cams]
            fmaps = []
            for i in range(0, len(imgs), ccfg["batch_cams"]):
                fmaps.append(dino.extract(imgs[i: i + ccfg["batch_cams"]]))
            fmap = torch.cat(fmaps).numpy()

            tmp = path.with_name(path.stem + ".tmp.npz")   # écriture atomique : jamais de fichier tronqué
            np.savez(tmp,
                     coord=pts[:, :3].astype(np.float32),
                     strength=pts[:, 3].astype(np.float32),
                     label=labels.astype(np.uint8),
                     fmap=fmap.astype(np.float16),
                     cam_idx=cam_idx,
                     uv=uv.astype(np.float16))
            tmp.replace(path)
        with open(out_dir / f"index_{split}.json", "w") as f:
            json.dump(index, f)
        msg = f"[preprocess] {split}: {len(index)} échantillons en {time.time() - t0:.0f}s"
        if fov_ratio:
            msg += f", {100 * np.mean(fov_ratio):.1f}% des points vus par au moins une caméra"
            msg += f", {100 * np.mean(occ_ratio):.1f}% des points du champ écartés comme occultés"
        print(msg)

    with open(meta_f, "w") as f:
        json.dump({**settings, "dino_dim": dino.dim}, f, indent=2)


if __name__ == "__main__":
    main()
