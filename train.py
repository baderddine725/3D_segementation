"""Étape 2 — entraînement d'une variante.

Exemples :
  python train.py --set model.mode=lidar                      # run A (référence)
  python train.py --set model.mode=concat                     # run B
  python train.py --set model.mode=concat_fov model.modality_dropout=0.2   # run C robuste
  python train.py --set model.backbone=mlp train.epochs=15    # sonde niveau 1 (rapide)
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import torch
import yaml

from anchored2d.config import base_parser, load_config
from anchored2d.engine import build_loader, build_model, evaluate, run_name, set_seed, to_device
from anchored2d.metrics import seg_loss
from anchored2d.model import count_params


def main():
    args = base_parser("Entraînement Anchored by 2D").parse_args()
    cfg = load_config(args.config, args.set)
    t = cfg["train"]
    set_seed(t["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(t["out_dir"]) / run_name(cfg)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    train_loader = build_loader(cfg, "train", train=True)
    val_loader = build_loader(cfg, "val", train=False)
    model = build_model(cfg).to(device)
    n_params = count_params(model)
    print(f"[train] {out.name} | {n_params / 1e6:.2f} M paramètres | {len(train_loader.dataset)} train "
          f"/ {len(val_loader.dataset)} val | device={device}")

    # Recette Pointcept PTv3 (configs/nuscenes/semseg-pt-v3m1-0-base.py) : les blocs transformer
    # (paramètres dont le nom contient « block », ~99 % du réseau) à lr × 0.1, le reste (stem, pooling,
    # tête, projection DINOv2, porte) à lr. Sans ça la perte diverge dès la fin du warm-up.
    scale = t.get("block_lr_scale", 0.1)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    blocks = [p for n, p in named if "block" in n]
    others = [p for n, p in named if "block" not in n]
    groups = [{"params": others, "lr": t["lr"]}]
    max_lr = [t["lr"]]
    if blocks:
        groups.append({"params": blocks, "lr": t["lr"] * scale})
        max_lr.append(t["lr"] * scale)
    opt = torch.optim.AdamW(groups, lr=t["lr"], weight_decay=t["weight_decay"])
    steps = max(1, t["epochs"] * len(train_loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=steps, pct_start=0.04,
                                                anneal_strategy="cos", div_factor=10.0,
                                                final_div_factor=100.0)
    use_amp = t["amp"] and device.type == "cuda"
    grid = cfg["data"]["grid_size"]

    # Reprise automatique : si last.pt contient l'état de l'optimiseur (processus tué, reboot…),
    # on repart de l'epoch suivante au lieu de tout refaire. (Les tirages aléatoires après la reprise
    # diffèrent d'un run ininterrompu : la reprise est notée dans train_summary.json.)
    start, best, resumed_from = 1, -1.0, None
    last = out / "last.pt"
    if t.get("resume", True) and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if "opt" in ck and ck["cfg"]["model"] == cfg["model"]:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            start, best, resumed_from = ck["epoch"] + 1, ck.get("best", -1.0), ck["epoch"]
            print(f"[train] reprise depuis {last} (epoch {ck['epoch']}, meilleur mIoU {100 * best:.2f})")
        else:
            print(f"[train] {last} sans état d'optimiseur : entraînement depuis zéro")
    if start == 1:
        with open(out / "log.csv", "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_miou", "val_miou_in_fov",
                                    "val_miou_out_fov", "lr", "time_s"])
    log_f = open(out / "log.csv", "a", newline="")
    log = csv.writer(log_f)

    def save_atomic(obj, path: Path):   # un kill pendant l'écriture ne corrompt pas le checkpoint
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)

    t_start = time.time()
    for epoch in range(start, t["epochs"] + 1):
        model.train()
        tot, nb, t0 = 0.0, 0, time.time()
        for batch in train_loader:
            b = to_device(batch, device, grid)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(b)
            loss = seg_loss(logits, b["label"], t["lovasz_weight"])
            if not math.isfinite(loss.item()):
                raise RuntimeError("perte non finie : baisse train.lr ou désactive train.amp")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        row = [epoch, tot / max(nb, 1), "", "", "", sched.get_last_lr()[0], time.time() - t0]
        msg = f"[train] epoch {epoch:3d}/{t['epochs']} loss {tot / max(nb, 1):.4f} ({time.time() - t0:.0f}s)"
        if epoch % t["eval_every"] == 0 or epoch == t["epochs"]:
            res = evaluate(model, val_loader, device, grid, amp=t["amp"])
            row[2:5] = [res["miou"], res["miou_in_fov"], res["miou_out_fov"]]
            msg += f" | val mIoU {100 * res['miou']:.2f} (in-FOV {100 * res['miou_in_fov']:.2f}, " \
                   f"out-FOV {100 * res['miou_out_fov']:.2f})"
            if res["miou"] > best:
                best = res["miou"]
                save_atomic({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "miou": best},
                            out / "best.pt")
                msg += " *"
        save_atomic({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "best": best,
                     "opt": opt.state_dict(), "sched": sched.state_dict()}, last)
        log.writerow(row)
        log_f.flush()
        print(msg, flush=True)
    log_f.close()
    summary = {"run": out.name, "best_val_miou": best, "params": n_params,
               "train_time_min": (time.time() - t_start) / 60, "resumed_from_epoch": resumed_from}
    with open(out / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[train] terminé : meilleur mIoU val = {100 * best:.2f}  -> {out}")


if __name__ == "__main__":
    main()
