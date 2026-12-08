"""Expérience « échelle » : sous-ensemble de nuScenes trainval à partir du découpage OFFICIEL.

  * scènes officielles : nuscenes-devkit create_splits_scenes() (env conda `fusion`) ;
  * train : 85 scènes tirées du train officiel (700) ; val : 25 scènes du val officiel (150) ;
    tirage sans remise, graine fixe 0, listes triées -> reproductible ; train ∩ val = ∅ vérifié ;
  * vérifie que chaque scène existe dans v1.0-trainval et que ses fichiers keyframe sont sur disque.

  ~/miniconda3/envs/fusion/bin/python tools/make_scale_splits.py \
      --nusc_root ~/data/nuscenes_full --out configs/splits_scale_85_25.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from nuscenes.utils.splits import create_splits_scenes

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nusc_root", required=True)
    p.add_argument("--version", default="v1.0-trainval")
    p.add_argument("--n_train", type=int, default=85)
    p.add_argument("--n_val", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    root = Path(args.nusc_root).expanduser()
    tdir = root / args.version

    official = create_splits_scenes()
    tr_all, va_all = sorted(official["train"]), sorted(official["val"])
    assert not set(tr_all) & set(va_all), "découpage officiel incohérent"
    rng = np.random.default_rng(args.seed)
    train = sorted(rng.choice(tr_all, args.n_train, replace=False).tolist())
    val = sorted(rng.choice(va_all, args.n_val, replace=False).tolist())
    assert not set(train) & set(val)

    # --- contrôle sur disque : scènes présentes, fichiers keyframe (LiDAR, lidarseg, 6 caméras) présents
    scenes = {s["name"]: s for s in json.loads((tdir / "scene.json").read_text())}
    samples = {s["token"]: s for s in json.loads((tdir / "sample.json").read_text())}
    lidarseg = {r["sample_data_token"]: r["filename"] for r in json.loads((tdir / "lidarseg.json").read_text())}
    sensors = {s["token"]: s["channel"] for s in json.loads((tdir / "sensor.json").read_text())}
    calib = {c["token"]: sensors[c["sensor_token"]] for c in json.loads((tdir / "calibrated_sensor.json").read_text())}
    with open(tdir / "sample_data.json") as f:
        sd_by = {}
        for r in json.load(f):
            if r.get("is_key_frame"):
                sd_by[(r["sample_token"], calib[r["calibrated_sensor_token"]])] = r
    counts, missing = {}, []
    for split, names in (("train", train), ("val", val)):
        n = 0
        for name in names:
            if name not in scenes:
                missing.append(f"scène {name}")
                continue
            tok = scenes[name]["first_sample_token"]
            while tok:
                lid = sd_by[(tok, "LIDAR_TOP")]
                files = [lid["filename"], lidarseg[lid["token"]]] + [sd_by[(tok, c)]["filename"] for c in CAMERAS]
                missing += [f for f in files if not (root / f).exists()]
                n += 1
                tok = samples[tok]["next"]
        counts[split] = n
    if missing:
        raise SystemExit(f"{len(missing)} fichiers/scènes manquants, ex. {missing[:5]}")

    out = {"source": "nuscenes-devkit create_splits_scenes (officiel)", "version": args.version,
           "seed": args.seed, "n_train_scenes": len(train), "n_val_scenes": len(val),
           "n_train_samples": counts["train"], "n_val_samples": counts["val"], "train": train, "val": val}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"[splits] {len(train)} scènes train ({counts['train']} échantillons), {len(val)} scènes val "
          f"({counts['val']} échantillons), aucun recouvrement, tous les fichiers présents -> {args.out}")


if __name__ == "__main__":
    main()
