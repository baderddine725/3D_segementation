"""Étape 4 — tableaux et figures pour la présentation, à partir de runs/*/results.json.

Sorties (dans figures/) :
  results.md / results.csv   tableau principal (moyenne ± écart-type sur les seeds)
  fig_miou.png               mIoU par variante
  fig_fov.png                mIoU dans / hors champ caméra
  fig_robustness.png         fusion avec et sans caméras
  fig_per_class_delta.png    gain IoU par classe (meilleure fusion − LiDAR seul)
  fig_qual_<i>.png           vue du dessus : vérité terrain | LiDAR seul | fusion | erreurs corrigées

  python tools/make_figures.py --runs runs --out figures
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchored2d.engine import RANGE_BINS  # noqa: E402
from anchored2d.nuscenes import CLASS_NAMES, IGNORE  # noqa: E402

RANGE_NAMES = [b[0] for b in RANGE_BINS]

# Couleur fixe par variante (suit l'entité, jamais le rang)
VARIANT_COLOR = {"lidar": "#257de0", "concat": "#f47230", "concat_fov": "#00b894", "gated": "#f2a600"}
VARIANT_LABEL = {"lidar": "LiDAR only", "concat": "+ DINOv2 (concat)",
                 "concat_fov": "+ DINOv2 + FOV", "gated": "+ DINOv2 (gated)"}
TEXT, GRID = "#333333", "#dddddd"
# Palette standard nuScenes-lidarseg (16 classes) pour les cartes sémantiques
CLASS_RGB = np.array([
    [112, 128, 144], [220, 20, 60], [255, 127, 80], [255, 158, 0], [233, 150, 70], [255, 61, 99],
    [0, 0, 230], [47, 79, 79], [255, 140, 0], [255, 99, 71], [0, 207, 191], [175, 0, 75],
    [75, 0, 75], [112, 180, 60], [222, 184, 135], [0, 175, 0]], dtype=np.float32) / 255.0

plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def variant_key(r):
    name = r["run"].rsplit("_s", 1)[0]       # ex. ptv3_concat_fov_md0.2
    return name


def load_results(runs_dir: Path):
    groups = defaultdict(list)
    for f in sorted(runs_dir.glob("*/results.json")):
        r = json.loads(f.read_text())
        groups[variant_key(r)].append(r)
    return groups


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return float("nan"), float("nan")
    return 100 * float(np.mean(vals)), 100 * float(np.std(vals))


def fmt(m, s, n):
    if np.isnan(m):
        return "–"
    return f"{m:.2f} ± {s:.2f}" if n > 1 else f"{m:.2f}"


def pooled_confusions(runs_dir: Path, rs, key: str = "normal"):
    """Matrices de confusion par échantillon val, sommées sur les seeds : (S, n, n) ou None."""
    mats = []
    for r in rs:
        f = runs_dir / r["run"] / "confusions.npz"
        if not f.exists():
            return None
        d = np.load(f)
        if key not in d.files:
            return None
        mats.append(d[key].astype(np.int64))
    if not mats or len({m.shape for m in mats}) != 1:
        return None
    return np.sum(mats, axis=0)


def _miou_batch(conf: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """mIoU de matrices de confusion (B, n, n), moyenné sur un ensemble FIXE de classes."""
    tp = np.diagonal(conf, axis1=1, axis2=2).astype(np.float64)
    denom = conf.sum(1) + conf.sum(2) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(denom > 0, tp / denom, 0.0)
    return iou[:, classes].mean(1)


def bootstrap_delta(conf_a: np.ndarray, conf_b: np.ndarray, n_boot: int = 2000, seed: int = 0,
                    groups: np.ndarray | None = None):
    """Δ mIoU (a − b) en points de %, avec IC 95 % par bootstrap APPARIÉ sur les échantillons val
    (les mêmes nuages rééchantillonnés pour les deux variantes). Les échantillons d'une même scène
    sont corrélés : par nuage, l'IC est plutôt optimiste. Avec `groups` (scène de chaque nuage), on
    rééchantillonne des SCÈNES entières (bootstrap par grappes) : IC honnête si assez de scènes."""
    s, n = conf_a.shape[0], conf_a.shape[1]
    classes = np.nonzero(conf_b.sum((0, 2)) > 0)[0]          # classes présentes dans la vérité terrain
    rng = np.random.default_rng(seed)
    if groups is None:
        w = np.stack([np.bincount(rng.integers(0, s, s), minlength=s) for _ in range(n_boot)])  # (B, S)
    else:
        uniq, gid = np.unique(groups, return_inverse=True)
        g = len(uniq)
        wg = np.stack([np.bincount(rng.integers(0, g, g), minlength=g) for _ in range(n_boot)])  # (B, G)
        w = wg[:, gid]                                                                          # (B, S)
    ca = (w @ conf_a.reshape(s, -1)).reshape(n_boot, n, n)
    cb = (w @ conf_b.reshape(s, -1)).reshape(n_boot, n, n)
    d = 100 * (_miou_batch(ca, classes) - _miou_batch(cb, classes))
    point = 100 * (_miou_batch(conf_a.sum(0, keepdims=True), classes)[0]
                   - _miou_batch(conf_b.sum(0, keepdims=True), classes)[0])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def fmt_delta(d):
    if d is None:
        return "–"
    p, lo, hi = d
    return f"{p:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def table(groups, out: Path, runs_dir: Path):
    rows = []
    for key, rs in groups.items():
        n = len(rs)
        r0 = rs[0]
        row = {
            "variant": key, "backbone": r0["backbone"], "mode": r0["mode"], "seeds": n,
            "miou": ms([r["normal"]["miou"] for r in rs]),
            "in_fov": ms([r["normal"]["miou_in_fov"] for r in rs]),
            "out_fov": ms([r["normal"]["miou_out_fov"] for r in rs]),
            "cam_off": ms([r.get("cameras_off", {}).get("miou") for r in rs]),
            "best_ckpt": ms([r.get("best_ckpt", {}).get("miou") for r in rs]),
            "range": {k: ms([r["normal"].get("miou_range", {}).get(k) for r in rs]) for k in RANGE_NAMES},
            "range_off": {k: ms([r.get("cameras_off", {}).get("miou_range", {}).get(k) for r in rs])
                          for k in RANGE_NAMES},
            "delta": None, "delta_cam_off": None,
        }
        base = groups.get(f"{r0['backbone']}_lidar")
        if r0["mode"] != "lidar" and base:
            # Δ calculé seed par seed seulement si les mêmes seeds existent des deux côtés
            seeds = {r["seed"] for r in rs} & {r["seed"] for r in base}
            ra = [r for r in rs if r["seed"] in seeds]
            rb = [r for r in base if r["seed"] in seeds]
            cb = pooled_confusions(runs_dir, rb)
            ca = pooled_confusions(runs_dir, ra)
            if ca is not None and cb is not None:
                row["delta"] = bootstrap_delta(ca, cb)
            co = pooled_confusions(runs_dir, ra, "cameras_off")
            if co is not None and cb is not None:
                row["delta_cam_off"] = bootstrap_delta(co, cb)
        rows.append(row)
    order = {m: i for i, m in enumerate(VARIANT_COLOR)}
    rows.sort(key=lambda r: (r["backbone"], order.get(r["mode"], 9), r["variant"]))
    md = ["| Variante | Backbone | Seeds | mIoU | Δ vs LiDAR [IC 95 %] | mIoU dans FOV | mIoU hors FOV "
          "| mIoU caméras coupées | Δ caméras coupées vs LiDAR | mIoU best.pt (sélection sur val, biaisé) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    csv = ["variant,backbone,mode,seeds,miou,miou_std,delta,delta_lo,delta_hi,in_fov,out_fov,cam_off,"
           "delta_cam_off,best_ckpt_miou," + ",".join(f"miou_{k}" for k in RANGE_NAMES)]
    for r in rows:
        n = r["seeds"]
        md.append(f"| {r['variant']} | {r['backbone']} | {n} | {fmt(*r['miou'], n)} | "
                  f"{fmt_delta(r['delta'])} | {fmt(*r['in_fov'], n)} | {fmt(*r['out_fov'], n)} | "
                  f"{fmt(*r['cam_off'], n)} | {fmt_delta(r['delta_cam_off'])} | "
                  f"{fmt(*r['best_ckpt'], n)} |")
        d = r["delta"] or (float("nan"),) * 3
        dc = r["delta_cam_off"] or (float("nan"),) * 3
        csv.append(",".join(map(str, [r["variant"], r["backbone"], r["mode"], n, *r["miou"], *d,
                                      r["in_fov"][0], r["out_fov"][0], r["cam_off"][0], dc[0],
                                      r["best_ckpt"][0], *[r["range"][k][0] for k in RANGE_NAMES]])))
    if any(not np.isnan(r["range"][k][0]) for r in rows for k in RANGE_NAMES):
        md += ["", "mIoU par tranche de distance (xy, repère LiDAR) — caméras présentes | caméras coupées", "",
               "| Variante | Backbone | Seeds | " + " | ".join(RANGE_NAMES) + " | "
               + " | ".join(f"{k} (caméras coupées)" for k in RANGE_NAMES) + " |",
               "|---|---|---|" + "---|" * (2 * len(RANGE_NAMES))]
        for r in rows:
            n = r["seeds"]
            md.append(f"| {r['variant']} | {r['backbone']} | {n} | "
                      + " | ".join(fmt(*r["range"][k], n) for k in RANGE_NAMES) + " | "
                      + " | ".join(fmt(*r["range_off"][k], n) for k in RANGE_NAMES) + " |")
    note = ("\nmIoU : checkpoint final (last.pt, budget fixe), moyenne ± écart-type sur les seeds, "
            "moyenné sur les classes présentes dans la vérité terrain val.\n"
            "Δ : différence de mIoU avec LiDAR seul (seeds communes, confusions sommées), IC 95 % par "
            "bootstrap apparié sur les nuages val ; val = 2 scènes, l'IC sous-estime la variance "
            "entre scènes.\n")
    (out / "results.md").write_text("\n".join(md) + "\n" + note)
    (out / "results.csv").write_text("\n".join(csv) + "\n")
    print("\n".join(md))
    return rows


def _bars(ax, labels, values, errs, colors):
    x = np.arange(len(labels))
    ax.bar(x, values, yerr=errs, color=colors, width=0.6, capsize=3,
           error_kw={"ecolor": TEXT, "elinewidth": 1})
    for xi, v in zip(x, values):
        if not np.isnan(v):
            ax.text(xi, v + 0.6, f"{v:.1f}", ha="center", va="bottom", color=TEXT, fontsize=10)
    ax.set_xticks(x, labels)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_miou(rows, out: Path, backbone: str):
    rs = [r for r in rows if r["backbone"] == backbone]
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    _bars(ax, [VARIANT_LABEL.get(r["mode"], r["mode"]) + ("\n(modality dropout)" if "_md" in r["variant"] else "")
               for r in rs], [r["miou"][0] for r in rs], [r["miou"][1] for r in rs],
          [VARIANT_COLOR.get(r["mode"], "#888") for r in rs])
    ax.set_ylabel("val mIoU (%)")
    ax.set_title(f"nuScenes 3D semantic segmentation — {backbone} backbone", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out / f"fig_miou_{backbone}.png")
    plt.close(fig)


def fig_fov(rows, out: Path, backbone: str):
    rs = [r for r in rows if r["backbone"] == backbone]
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(2)
    w = 0.8 / len(rs)
    for i, r in enumerate(rs):
        vals = [r["in_fov"][0], r["out_fov"][0]]
        ax.bar(x + (i - (len(rs) - 1) / 2) * w, vals, width=w * 0.92,
               color=VARIANT_COLOR.get(r["mode"], "#888"), label=VARIANT_LABEL.get(r["mode"], r["mode"]))
    ax.set_xticks(x, ["Points seen by a camera", "Points outside camera FOV"])
    ax.set_ylabel("val mIoU (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.set_title("Where does fusion help?", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out / f"fig_fov_{backbone}.png")
    plt.close(fig)


def fig_robustness(rows, out: Path, backbone: str):
    rs = [r for r in rows if r["backbone"] == backbone]
    base = next((r for r in rs if r["mode"] == "lidar"), None)
    fus = [r for r in rs if r["mode"] != "lidar" and not np.isnan(r["cam_off"][0])]
    if not fus:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(fus))
    for i, r in enumerate(fus):
        c = VARIANT_COLOR.get(r["mode"], "#888")
        ax.plot([r["cam_off"][0], r["miou"][0]], [i, i], color=GRID, linewidth=2, zorder=1)
        ax.scatter([r["miou"][0]], [i], color=c, s=70, zorder=2, label="cameras on" if i == 0 else None)
        ax.scatter([r["cam_off"][0]], [i], facecolor="white", edgecolor=c, linewidth=2, s=70, zorder=2,
                   label="cameras off" if i == 0 else None)
    if base:
        ax.axvline(base["miou"][0], color=VARIANT_COLOR["lidar"], linestyle="--", linewidth=1.5,
                   label="LiDAR only")
    ax.set_yticks(y, [r["variant"] for r in fus])
    ax.set_xlabel("val mIoU (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.margins(y=0.3)
    ax.set_title("Robustness to camera loss", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out / f"fig_robustness_{backbone}.png")
    plt.close(fig)


def fig_range(rows, out: Path, backbone: str):
    """mIoU par tranche de distance, une barre par variante (caméras présentes)."""
    rs = [r for r in rows if r["backbone"] == backbone and not np.isnan(r["range"][RANGE_NAMES[0]][0])]
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(RANGE_NAMES))
    w = 0.8 / len(rs)
    for i, r in enumerate(rs):
        vals = [r["range"][k][0] for k in RANGE_NAMES]
        errs = [r["range"][k][1] if r["seeds"] > 1 else 0 for k in RANGE_NAMES]
        ax.bar(x + (i - (len(rs) - 1) / 2) * w, vals, yerr=errs, width=w * 0.92, capsize=2,
               error_kw={"ecolor": TEXT, "elinewidth": 1}, color=VARIANT_COLOR.get(r["mode"], "#888"),
               label=VARIANT_LABEL.get(r["mode"], r["mode"]) + (" (md)" if "_md" in r["variant"] else ""))
    ax.set_xticks(x, [f"{k}" for k in RANGE_NAMES])
    ax.set_xlabel("distance to sensor (xy)")
    ax.set_ylabel("val mIoU (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Fusion gain vs. distance", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out / f"fig_range_{backbone}.png")
    plt.close(fig)


def per_class(groups, out: Path, backbone: str):
    def mean_iou(rs):
        return np.array([np.nanmean([np.nan if r["normal"]["iou"][c] is None else r["normal"]["iou"][c]
                                     for r in rs]) for c in CLASS_NAMES])
    base_key = f"{backbone}_lidar"
    if base_key not in groups:
        return
    fusion = {k: v for k, v in groups.items() if k.startswith(backbone + "_") and k != base_key}
    if not fusion:
        return
    best_key = max(fusion, key=lambda k: np.mean([r["normal"]["miou"] for r in fusion[k]]))
    delta = 100 * (mean_iou(fusion[best_key]) - mean_iou(groups[base_key]))
    order = np.argsort(np.nan_to_num(delta, nan=-1e9))
    fig, ax = plt.subplots(figsize=(7, 5.5))
    vals = delta[order]
    colors = ["#00b894" if v >= 0 else "#ec4647" for v in np.nan_to_num(vals)]
    ax.barh(np.arange(len(vals)), np.nan_to_num(vals), color=colors, height=0.65)
    ax.set_yticks(np.arange(len(vals)), [CLASS_NAMES[i] for i in order])
    ax.axvline(0, color=TEXT, linewidth=0.8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Δ IoU (percentage points)")
    ax.set_title(f"Per-class gain: {best_key} vs {base_key}", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out / f"fig_per_class_delta_{backbone}.png")
    plt.close(fig)


def qualitative(runs_dir: Path, groups, out: Path, cache_dir: Path, backbone: str):
    base = groups.get(f"{backbone}_lidar")
    fusion = {k: v for k, v in groups.items() if k.startswith(backbone + "_") and not k.endswith("_lidar")}
    if not base or not fusion:
        return
    best_key = max(fusion, key=lambda k: np.mean([r["normal"]["miou"] for r in fusion[k]]))
    pb = np.load(runs_dir / base[0]["run"] / "preds.npz")
    pf = np.load(runs_dir / fusion[best_key][0]["run"] / "preds.npz")
    index = json.loads((cache_dir / "index_val.json").read_text())
    for key in pb.files:
        if key not in pf.files:
            continue
        raw = np.load(cache_dir / index[int(key)]["file"])
        xy, gt = raw["coord"][:, :2], raw["label"]
        m = (np.abs(xy) < 40).all(1)
        p_b, p_f = pb[key], pf[key]
        fixed = (p_b != gt) & (p_f == gt) & (gt != IGNORE)
        broken = (p_b == gt) & (p_f != gt) & (gt != IGNORE)
        fig, axs = plt.subplots(1, 4, figsize=(18, 4.8))
        panels = [("Ground truth", gt), ("LiDAR only", p_b), (best_key, p_f)]
        for ax, (title, lab) in zip(axs[:3], panels):
            col = np.where((lab == IGNORE)[:, None], 0.85, CLASS_RGB[np.minimum(lab, 15)])
            ax.scatter(xy[m, 0], xy[m, 1], c=col[m], s=0.3, linewidths=0)
            ax.set_title(title, color=TEXT)
        axs[3].scatter(xy[m, 0], xy[m, 1], c="#dddddd", s=0.3, linewidths=0)
        axs[3].scatter(xy[m & fixed, 0], xy[m & fixed, 1], c="#00b894", s=1.5, linewidths=0,
                       label=f"fixed by fusion ({fixed.sum()})")
        axs[3].scatter(xy[m & broken, 0], xy[m & broken, 1], c="#ec4647", s=1.5, linewidths=0,
                       label=f"broken by fusion ({broken.sum()})")
        axs[3].legend(frameon=False, loc="lower left", markerscale=6, fontsize=9)
        axs[3].set_title("Differences", color=TEXT)
        for ax in axs:
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        handles = [plt.Line2D([], [], marker="s", linestyle="", color=CLASS_RGB[i], label=n)
                   for i, n in enumerate(CLASS_NAMES)]
        fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.08, 1, 0.94))
        fig.savefig(out / f"fig_qual_{backbone}_{key}.png")
        plt.close(fig)


def curves(runs_dir: Path, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    drawn = False
    for f in sorted(runs_dir.glob("*_s0/log.csv")):
        if sum(1 for _ in open(f)) < 2:   # run démarré, aucune epoch terminée
            continue
        data = np.genfromtxt(f, delimiter=",", names=True)
        data = np.atleast_1d(data)
        ok = ~np.isnan(data["val_miou"])
        if ok.sum() == 0:
            continue
        mode = next((m for m in sorted(VARIANT_COLOR, key=len, reverse=True) if f"_{m}" in f.parent.name), None)
        ax.plot(data["epoch"][ok], 100 * data["val_miou"][ok], marker="o", markersize=4, linewidth=2,
                color=VARIANT_COLOR.get(mode, "#888"), label=f.parent.name)
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    ax.set_xlabel("epoch")
    ax.set_ylabel("val mIoU (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Learning curves (seed 0)", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig_curves.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="figures")
    p.add_argument("--cache", default="cache")
    args = p.parse_args()
    runs_dir, out, cache = Path(args.runs), Path(args.out), Path(args.cache)
    out.mkdir(parents=True, exist_ok=True)
    groups = load_results(runs_dir)
    if not groups:
        raise SystemExit("aucun results.json : lance d'abord evaluate.py sur tes runs")
    rows = table(groups, out, runs_dir)
    for backbone in sorted({r["backbone"] for r in rows}):
        fig_miou(rows, out, backbone)
        fig_fov(rows, out, backbone)
        fig_robustness(rows, out, backbone)
        fig_range(rows, out, backbone)
        per_class(groups, out, backbone)
        qualitative(runs_dir, groups, out, cache, backbone)
    curves(runs_dir, out)
    print(f"[figures] écrites dans {out}/")


if __name__ == "__main__":
    main()
