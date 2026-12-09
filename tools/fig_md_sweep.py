"""Balayage du modality dropout (PTv3 concat_fov, mini, seed 0) : mIoU caméras présentes vs coupées.

  python tools/fig_md_sweep.py \
      --point 0.0=runs_mdsweep/ptv3_concat_fov_md0.0_s0 \
      --point 0.2=evals_range/ptv3_concat_fov_md0.2_s0 \
      --point 0.5=runs_mdsweep/ptv3_concat_fov_md0.5_s0 \
      --lidar evals_range/ptv3_lidar_s0 --out figures_mdsweep
Chaque dossier contient results.json + confusions.npz (evaluate.py).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.make_figures import GRID, TEXT, VARIANT_COLOR, bootstrap_delta, fmt_delta  # noqa: E402


def load(d: Path):
    return json.loads((d / "results.json").read_text()), np.load(d / "confusions.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", action="append", required=True, help="p=dossier")
    ap.add_argument("--lidar", required=True)
    ap.add_argument("--out", default="figures_mdsweep")
    ap.add_argument("--label", default="nuScenes-mini, seed 0")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lr, lc = load(Path(args.lidar))
    base = 100 * lr["normal"]["miou"]
    pts = []
    for spec in args.point:
        p, d = spec.split("=", 1)
        r, c = load(Path(d))
        assert (c["index"] == lc["index"]).all(), "jeux val différents"
        pts.append({"p": float(p), "dir": d, "on": 100 * r["normal"]["miou"],
                    "off": 100 * r["cameras_off"]["miou"],
                    "in": 100 * r["normal"]["miou_in_fov"], "out": 100 * r["normal"]["miou_out_fov"],
                    "d_on": bootstrap_delta(c["normal"], lc["normal"]),
                    "d_off": bootstrap_delta(c["cameras_off"], lc["normal"])})
    pts.sort(key=lambda x: x["p"])

    md = [f"Balayage modality dropout — PTv3 concat_fov, {args.label} (last.pt). "
          f"LiDAR seul (seed 0) : {base:.2f} mIoU.", "",
          "| p | mIoU caméras | Δ vs LiDAR [IC 95 %] | mIoU caméras coupées | Δ coupées vs LiDAR [IC 95 %] "
          "| dans FOV | hors FOV | source |", "|---|---|---|---|---|---|---|---|"]
    for x in pts:
        md.append(f"| {x['p']:.1f} | {x['on']:.2f} | {fmt_delta(x['d_on'])} | {x['off']:.2f} | "
                  f"{fmt_delta(x['d_off'])} | {x['in']:.2f} | {x['out']:.2f} | `{x['dir']}` |")
    (out / "md_sweep.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    fig, ax = plt.subplots(figsize=(6, 5))
    xs, ys = [x["off"] for x in pts], [x["on"] for x in pts]
    ax.plot(xs, ys, color=GRID, linewidth=2, zorder=1)
    ax.scatter(xs, ys, s=80, color=VARIANT_COLOR["concat_fov"], zorder=2)
    for x in pts:
        ax.annotate(f"p = {x['p']:.1f}", (x["off"], x["on"]), textcoords="offset points", xytext=(8, -14),
                    color=TEXT, fontsize=10)
    ax.axhline(base, color=VARIANT_COLOR["lidar"], linestyle="--", linewidth=1.5,
               label=f"LiDAR only ({base:.1f})")
    ax.axvline(base, color=VARIANT_COLOR["lidar"], linestyle="--", linewidth=1.5)
    ax.set_xlabel("val mIoU, cameras off (%)")
    ax.set_ylabel("val mIoU, cameras on (%)")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Modality dropout: accuracy vs. robustness", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig_md_sweep.png", dpi=150)
    plt.close(fig)
    print(f"[sweep] {out}/fig_md_sweep.png, {out}/md_sweep.md")


if __name__ == "__main__":
    main()
