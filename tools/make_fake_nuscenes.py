"""Génère un mini-jeu « nuScenes » synthétique (mêmes fichiers et tables JSON que le vrai) pour tester
tout le pipeline en quelques minutes, avant d'avoir le vrai jeu de données.

  python tools/make_fake_nuscenes.py --out /tmp/fake_nusc
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

CAMS = [("CAM_FRONT", 0), ("CAM_FRONT_RIGHT", -55), ("CAM_BACK_RIGHT", -110),
        ("CAM_BACK", 180), ("CAM_BACK_LEFT", 110), ("CAM_FRONT_LEFT", 55)]
CATS = ["noise", "vehicle.car", "flat.driveable_surface", "static.manmade", "static.vegetation",
        "human.pedestrian.adult", "flat.sidewalk"]


def tok():
    return uuid.uuid4().hex


def rot_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    return [float(w), float(x), float(y), float(z)]


def yaw(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def make_cloud(rng):
    pts, lab = [], []
    g = rng.uniform(-40, 40, (12000, 2))
    side = np.abs(g[:, 1]) > 8
    pts.append(np.c_[g, np.full(len(g), -1.8) + rng.normal(0, 0.02, len(g))])
    lab.append(np.where(side, 6, 2))                                   # trottoir / route
    for _ in range(6):                                                 # voitures
        c = rng.uniform(-30, 30, 2) * np.array([1, 0.2])
        b = rng.uniform([-2, -1, -1.8], [2, 1, -0.3], (600, 3))
        b[:, :2] += c
        pts.append(b)
        lab.append(np.full(600, 1))
    for s in (-1, 1):                                                  # façades
        w = np.c_[rng.uniform(-40, 40, 3000), np.full(3000, 15 * s), rng.uniform(-1.8, 6, 3000)]
        pts.append(w)
        lab.append(np.full(3000, 3))
    for _ in range(8):                                                 # arbres
        c = np.r_[rng.uniform(-35, 35), rng.choice([-11, 11])]
        t = np.c_[c + rng.normal(0, 1.2, (400, 2)), rng.uniform(0, 5, 400)]
        pts.append(t)
        lab.append(np.full(400, 4))
    for _ in range(5):                                                 # piétons
        c = np.r_[rng.uniform(-20, 20), rng.choice([-9, 9])]
        p = np.c_[c + rng.normal(0, 0.2, (80, 2)), rng.uniform(-1.8, 0, 80)]
        pts.append(p)
        lab.append(np.full(80, 5))
    xyz = np.concatenate(pts).astype(np.float32)
    labels = np.concatenate(lab).astype(np.uint8)
    inten = rng.uniform(0, 100, len(xyz)).astype(np.float32)
    ring = np.zeros(len(xyz), dtype=np.float32)
    return np.c_[xyz, inten, ring].astype(np.float32), labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/tmp/fake_nusc")
    p.add_argument("--samples_per_scene", type=int, default=4)
    args = p.parse_args()
    root = Path(args.out)
    ver = root / "v1.0-mini"
    for d in [ver, root / "samples/LIDAR_TOP", root / "lidarseg/v1.0-mini"] + \
             [root / f"samples/{c}" for c, _ in CAMS]:
        d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    T = {k: [] for k in ["scene", "sample", "sample_data", "calibrated_sensor", "ego_pose", "sensor",
                         "category", "lidarseg"]}
    T["category"] = [{"token": tok(), "name": n, "description": "", "index": i} for i, n in enumerate(CATS)]
    sensors = {}
    for ch in ["LIDAR_TOP"] + [c for c, _ in CAMS]:
        sensors[ch] = tok()
        T["sensor"].append({"token": sensors[ch], "channel": ch,
                            "modality": "lidar" if ch.startswith("LIDAR") else "camera"})
    calib = {"LIDAR_TOP": tok()}
    T["calibrated_sensor"].append({"token": calib["LIDAR_TOP"], "sensor_token": sensors["LIDAR_TOP"],
                                   "translation": [0.9, 0.0, 1.8], "rotation": [1, 0, 0, 0],
                                   "camera_intrinsic": []})
    base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)  # axes caméra -> ego
    for ch, deg in CAMS:
        calib[ch] = tok()
        T["calibrated_sensor"].append({
            "token": calib[ch], "sensor_token": sensors[ch], "translation": [1.0, 0.0, 1.5],
            "rotation": rot_to_quat(yaw(deg) @ base),
            "camera_intrinsic": [[1266.0, 0, 800.0], [0, 1266.0, 450.0], [0, 0, 1]]})
    for scene_name in ["scene-0061", "scene-0103"]:
        stoks = [tok() for _ in range(args.samples_per_scene)]
        scene_tok = tok()
        T["scene"].append({"token": scene_tok, "name": scene_name, "first_sample_token": stoks[0],
                           "last_sample_token": stoks[-1], "nbr_samples": len(stoks)})
        for i, st in enumerate(stoks):
            T["sample"].append({"token": st, "scene_token": scene_tok, "timestamp": i,
                                "prev": stoks[i - 1] if i else "",
                                "next": stoks[i + 1] if i + 1 < len(stoks) else ""})
            ep = tok()
            T["ego_pose"].append({"token": ep, "translation": [float(i), 0, 0], "rotation": [1, 0, 0, 0]})
            cloud, labels = make_cloud(rng)
            cloud[:, 0] -= 0.9                                        # repère capteur
            sd = tok()
            fn = f"samples/LIDAR_TOP/{sd}.pcd.bin"
            cloud.tofile(root / fn)
            T["sample_data"].append({"token": sd, "sample_token": st, "ego_pose_token": ep,
                                     "calibrated_sensor_token": calib["LIDAR_TOP"], "filename": fn,
                                     "is_key_frame": True, "width": 0, "height": 0})
            lfn = f"lidarseg/v1.0-mini/{sd}_lidarseg.bin"
            labels.tofile(root / lfn)
            T["lidarseg"].append({"token": sd, "sample_data_token": sd, "filename": lfn})
            for ch, _ in CAMS:
                cd = tok()
                cfn = f"samples/{ch}/{cd}.jpg"
                img = (rng.uniform(0, 255, (90, 160, 3))).astype(np.uint8)
                Image.fromarray(img).resize((1600, 900)).save(root / cfn, quality=70)
                T["sample_data"].append({"token": cd, "sample_token": st, "ego_pose_token": ep,
                                         "calibrated_sensor_token": calib[ch], "filename": cfn,
                                         "is_key_frame": True, "width": 1600, "height": 900})
    for k, v in T.items():
        (ver / f"{k}.json").write_text(json.dumps(v))
    print(f"[fake] nuScenes synthétique écrit dans {root}")


if __name__ == "__main__":
    main()
