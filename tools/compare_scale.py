"""Tableau combiné : nuScenes-mini (8 scènes train / 2 val) vs sous-ensemble 85 / 25 scènes,
pour A (LiDAR seul) et C (concat_fov + modality dropout 0.2), même protocole d'évaluation.

  python tools/compare_scale.py --mini evals_range --scale runs_scale --out figures_scale

Δ = C − A sur le MÊME jeu val (confusions sommées sur les seeds communes), IC 95 % par bootstrap apparié
par nuage ; pour le jeu 25 scènes, IC par grappes de scènes en plus (plus honnête). Les chiffres
absolus mini vs 85 scènes ne sont pas sur le même jeu val : comparer surtout les Δ.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.make_figures import RANGE_NAMES, bootstrap_delta, fmt_delta  # noqa: E402

A, C = "ptv3_lidar", "ptv3_concat_fov_md0.2"


def runs(d: Path, prefix: str, seeds=None):
    out = []
    for f in sorted(d.glob(f"{prefix}_s*/results.json")):
        r = json.loads(f.read_text())
        if seeds is None or r["seed"] in seeds:
            out.append((r, np.load(f.parent / "confusions.npz")))
    return out


def pooled(rs, key):
    return np.sum([c[key].astype(np.int64) for _, c in rs], axis=0)


def mean(rs, getter):
    v = [getter(r) for r, _ in rs]
    v = [x for x in v if x is not None]
    return 100 * float(np.mean(v)) if v else float("nan")


def std(rs, getter):
    v = [getter(r) for r, _ in rs]
    v = [x for x in v if x is not None]
    return 100 * float(np.std(v, ddof=1)) if len(v) > 1 else None


def pm(m, sd):
    return f"{m:.2f}" if sd is None else f"{m:.2f}±{sd:.2f}"


def block(label, d: Path, seeds, scene_ci: bool):
    ra, rc = runs(d, A, seeds), runs(d, C, seeds)
    if not ra or not rc:
        return None
    common = {r["seed"] for r, _ in ra} & {r["seed"] for r, _ in rc}
    ra = [x for x in ra if x[0]["seed"] in common]
    rc = [x for x in rc if x[0]["seed"] in common]
    ca, cc = pooled(ra, "normal"), pooled(rc, "normal")
    groups = ra[0][1]["scene"] if scene_ci and "scene" in ra[0][1].files else None
    row = {
        "label": label, "seeds": sorted(common), "n_val": int(ca.shape[0]),
        "n_scenes": len(set(ra[0][1]["scene"].tolist())) if "scene" in ra[0][1].files else None,
        "A": mean(ra, lambda r: r["normal"]["miou"]), "C": mean(rc, lambda r: r["normal"]["miou"]),
        "A_sd": std(ra, lambda r: r["normal"]["miou"]), "C_sd": std(rc, lambda r: r["normal"]["miou"]),
        "C_off": mean(rc, lambda r: r["cameras_off"]["miou"]),
        "A_in": mean(ra, lambda r: r["normal"]["miou_in_fov"]), "C_in": mean(rc, lambda r: r["normal"]["miou_in_fov"]),
        "A_out": mean(ra, lambda r: r["normal"]["miou_out_fov"]),
        "C_out": mean(rc, lambda r: r["normal"]["miou_out_fov"]),
        "d": bootstrap_delta(cc, ca), "d_scene": bootstrap_delta(cc, ca, groups=groups) if groups is not None else None,
        "d_off": bootstrap_delta(pooled(rc, "cameras_off"), ca),
        "range": {},
    }
    if "normal_range" in ra[0][1].files:
        ar, cr = pooled(ra, "normal_range"), pooled(rc, "normal_range")
        for k, name in enumerate(RANGE_NAMES):
            row["range"][name] = (mean(ra, lambda r: r["normal"]["miou_range"][name]),
                                  mean(rc, lambda r: r["normal"]["miou_range"][name]),
                                  bootstrap_delta(cr[:, k], ar[:, k]))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mini", default="evals_range")
    ap.add_argument("--scale", default="runs_scale")
    ap.add_argument("--out", default="figures_scale")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [block("mini (8 sc. train / 2 sc. val), seed 0", Path(args.mini), {0}, False),
            block("mini (8 / 2), 3 seeds", Path(args.mini), None, False),
            block("85 sc. train / 25 sc. val, seed 0", Path(args.scale), {0}, True),
            block("85 sc. train / 25 sc. val, 3 seeds", Path(args.scale), {0, 1, 2}, True)]
    if rows[-1] and len(rows[-1]["seeds"]) < 2:
        rows[-1] = None
    rows = [r for r in rows if r]
    md = ["# mini vs sous-ensemble 85 scènes — A (LiDAR seul) vs C (concat_fov + modality dropout 0.2)", "",
          "| Données | Seeds | Nuages val | A mIoU | C mIoU | Δ C−A [IC 95 %, par nuage] | Δ [IC 95 %, par scène] "
          "| C caméras coupées | Δ C coupées − A | A / C dans FOV | A / C hors FOV |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['label']} | {','.join(map(str, r['seeds']))} | {r['n_val']} | {pm(r['A'], r['A_sd'])} | {pm(r['C'], r['C_sd'])} | "
                  f"{fmt_delta(r['d'])} | {fmt_delta(r['d_scene']) if r['d_scene'] else '– (2 scènes)'} | "
                  f"{r['C_off']:.2f} | {fmt_delta(r['d_off'])} | {r['A_in']:.1f} / {r['C_in']:.1f} | "
                  f"{r['A_out']:.1f} / {r['C_out']:.1f} |")
    if any(r["range"] for r in rows):
        md += ["", "## Par tranche de distance (A mIoU / C mIoU, Δ C−A [IC 95 % par nuage])", "",
               "| Données | " + " | ".join(RANGE_NAMES) + " |", "|---|" + "---|" * len(RANGE_NAMES)]
        for r in rows:
            if r["range"]:
                md.append(f"| {r['label']} | " + " | ".join(
                    f"{a:.1f} / {c:.1f}, {fmt_delta(d)}" for a, c, d in (r["range"][k] for k in RANGE_NAMES)) + " |")
    md += ["", "Protocole identique : last.pt, mIoU sur les classes présentes dans la vérité terrain val, "
           "Δ apparié sur le même jeu val. Les jeux val diffèrent entre mini et 85 scènes : comparer les Δ, "
           "pas les valeurs absolues. 85 scènes : 25 epochs (vs 50 sur mini) mais ~10× plus d'itérations."]
    (out / "compare_mini_vs_85.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
