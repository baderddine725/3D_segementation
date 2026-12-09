"""Figure 1 — les features DINOv2 projetées sur le nuage sont-elles sémantiques ?
ACP (3 composantes) des features par point -> couleurs RGB, affichées :
  (a) sur l'image CAM_FRONT, (b) en vue du dessus, (c) à côté de la vérité terrain.

  python tools/viz_dino_pca.py --cache cache --split val --index 0 --out figures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchored2d.dataset import sample_point_features  # noqa: E402
from anchored2d.nuscenes import IGNORE  # noqa: E402
from tools.make_figures import CLASS_RGB  # noqa: E402


def pca_rgb(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(0)
    _, _, vt = np.linalg.svd(x[np.random.default_rng(0).permutation(len(x))[:20000]], full_matrices=False)
    y = x @ vt[:3].T
    lo, hi = np.percentile(y, 2, 0), np.percentile(y, 98, 0)
    return np.clip((y - lo) / (hi - lo + 1e-8), 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="cache")
    p.add_argument("--split", default="val")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    cache, out = Path(args.cache), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    entry = json.loads((cache / f"index_{args.split}.json").read_text())[args.index]
    raw = np.load(cache / entry["file"])
    cam_idx = raw["cam_idx"].astype(np.int64)
    feats = sample_point_features(torch.from_numpy(raw["fmap"]), cam_idx, raw["uv"]).numpy()
    vis = cam_idx >= 0
    rgb = np.full((len(cam_idx), 3), 0.8, dtype=np.float32)
    rgb[vis] = pca_rgb(feats[vis])
    xy, gt = raw["coord"][:, :2], raw["label"]
    m = (np.abs(xy) < 40).all(1)

    fig, axs = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    front = entry["cams"].index("CAM_FRONT") if "CAM_FRONT" in entry["cams"] else 0
    img = Image.open(entry["images"][front]).convert("RGB")
    W, H = img.size
    sel = cam_idx == front
    uv = raw["uv"][sel].astype(np.float32)
    u, v = ((uv[:, 0] + 1) * W - 1) / 2, ((uv[:, 1] + 1) * H - 1) / 2
    axs[0].imshow(img)
    axs[0].scatter(u, v, c=rgb[sel], s=1.2, linewidths=0)
    axs[0].set_title("(a) PCA of DINOv2 features, projected LiDAR points on CAM_FRONT")
    axs[1].scatter(xy[m, 0], xy[m, 1], c=rgb[m], s=0.3, linewidths=0)
    axs[1].set_title("(b) Same PCA on the point cloud (grey = outside camera FOV)")
    col = np.where((gt == IGNORE)[:, None], 0.85, CLASS_RGB[np.minimum(gt, 15)])
    axs[2].scatter(xy[m, 0], xy[m, 1], c=col[m], s=0.3, linewidths=0)
    axs[2].set_title("(c) lidarseg ground truth")
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axs[1:]:
        ax.set_aspect("equal")
    fig.tight_layout()
    path = out / f"fig_dino_pca_{args.split}_{args.index}.png"
    fig.savefig(path, dpi=150)
    print(f"[pca] {path} — {100 * vis.mean():.1f}% des points dans le champ des caméras")


if __name__ == "__main__":
    main()
