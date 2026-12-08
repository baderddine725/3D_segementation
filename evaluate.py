"""Étape 3 — évaluation complète d'un run :
  * mIoU / IoU par classe sur tous les points du nuage,
  * mIoU dans / hors du champ des caméras,
  * test de robustesse « caméras coupées » (run D) pour les modes avec fusion,
  * matrices de confusion par échantillon (intervalles de confiance par bootstrap dans make_figures),
  * prédictions sauvegardées pour quelques échantillons (figures qualitatives).

Checkpoint évalué : last.pt par défaut (budget fixe, AUCUNE sélection sur val). nuScenes-mini n'a pas
de jeu de test séparé : choisir best.pt sur val puis rapporter val donnerait un chiffre biaisé vers le
haut. Le mIoU de best.pt (mesuré pendant l'entraînement) est quand même noté, à titre indicatif.

  python evaluate.py --run runs/ptv3_concat_fov_md0.2_s0
  python evaluate.py --run runs/ptv3_lidar_s0 --out evals_range/ptv3_lidar_s0   # sans toucher au run
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from anchored2d.engine import build_loader, build_model, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--ckpt", default="last.pt")
    p.add_argument("--save_preds", type=int, nargs="*", default=[0, 20, 40, 60])
    p.add_argument("--out", default=None,
                   help="dossier de sortie (défaut : le dossier du run). Le run lui-même n'est pas modifié.")
    args = p.parse_args()
    run = Path(args.run)
    out = Path(args.out) if args.out else run
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(run / args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    cfg["data"]["num_workers"] = min(cfg["data"]["num_workers"], 4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.to(device)
    loader = build_loader(cfg, "val", train=False)
    grid, amp = cfg["data"]["grid_size"], cfg["train"]["amp"]
    keep = {i for i in args.save_preds if i < len(loader.dataset)}

    res = evaluate(model, loader, device, grid, amp=amp, keep_preds=keep)
    preds, per_sample = res.pop("preds"), res.pop("per_sample")
    per_sample_rng = res.pop("per_sample_range")
    results = {"run": run.name, "mode": cfg["model"]["mode"], "backbone": cfg["model"]["backbone"],
               "seed": cfg["train"]["seed"], "ckpt": args.ckpt, "epoch": ck.get("epoch"),
               "normal": res}
    best = run / "best.pt"
    if best.exists():
        bk = torch.load(best, map_location="cpu", weights_only=False)
        results["best_ckpt"] = {"epoch": bk.get("epoch"), "miou": bk.get("miou")}
    msg = f"[eval] {run.name} ({args.ckpt}): mIoU {100 * res['miou']:.2f} | in-FOV " \
          f"{100 * res['miou_in_fov']:.2f} | out-FOV {100 * res['miou_out_fov']:.2f} | distance " + \
          " / ".join(f"{k} {100 * v:.1f}" for k, v in res["miou_range"].items())
    order = sorted(per_sample)
    scenes = [loader.dataset.index[i].get("scene", "") for i in order]
    conf = {"index": np.array(order), "scene": np.array(scenes),
            "normal": np.stack([per_sample[i] for i in order]),
            "normal_range": np.stack([per_sample_rng[i] for i in order])}
    if cfg["model"]["mode"] != "lidar":
        drop = evaluate(model, loader, device, grid, drop_cameras=True, amp=amp)
        drop.pop("preds")
        ps, psr = drop.pop("per_sample"), drop.pop("per_sample_range")
        conf["cameras_off"] = np.stack([ps[i] for i in order])
        conf["cameras_off_range"] = np.stack([psr[i] for i in order])
        results["cameras_off"] = drop
        msg += f" | caméras coupées {100 * drop['miou']:.2f}"
    results["source_run"] = str(run)
    with open(out / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    np.savez_compressed(out / "confusions.npz", **conf)
    np.savez_compressed(out / "preds.npz", **{str(k): v for k, v in preds.items()})
    print(msg)


if __name__ == "__main__":
    main()
