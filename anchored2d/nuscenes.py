"""Lecteur nuScenes minimal (sans nuscenes-devkit) : tables JSON, nuages LiDAR, labels lidarseg,
calibrations et projection LiDAR -> caméras.

La chaîne de projection reprend celle du devkit (map_pointcloud_to_image) :
  LiDAR -> ego(t_lidar) -> global -> ego(t_cam) -> caméra -> plan image (intrinsèques).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")

# Les 16 classes officielles du benchmark nuScenes-lidarseg
CLASS_NAMES = (
    "barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle", "pedestrian",
    "traffic_cone", "trailer", "truck", "driveable_surface", "other_flat", "sidewalk",
    "terrain", "manmade", "vegetation",
)
IGNORE = 255

# Catégorie nuScenes (32 classes) -> classe du benchmark (16). Absente = ignorée.
_GENERAL_TO_CHALLENGE = {
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "movable_object.barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone",
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
    "flat.driveable_surface": "driveable_surface",
    "flat.other": "other_flat",
    "flat.sidewalk": "sidewalk",
    "flat.terrain": "terrain",
    "static.manmade": "manmade",
    "static.vegetation": "vegetation",
}

# Découpage officiel de nuScenes-mini (nuscenes/utils/splits.py)
MINI_SPLITS = {
    "train": ["scene-0061", "scene-0553", "scene-0655", "scene-0757",
              "scene-0796", "scene-1077", "scene-1094", "scene-1100"],
    "val": ["scene-0103", "scene-0916"],
}


def quat_to_rot(q) -> np.ndarray:
    """Quaternion nuScenes [w, x, y, z] -> matrice de rotation 3x3."""
    w, x, y, z = q
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _pose(record) -> tuple[np.ndarray, np.ndarray]:
    return quat_to_rot(record["rotation"]), np.asarray(record["translation"], dtype=np.float64)


@dataclass
class CamInfo:
    name: str
    path: Path
    K: np.ndarray          # 3x3
    R_cs: np.ndarray       # caméra -> ego
    t_cs: np.ndarray
    R_ep: np.ndarray       # ego -> global (au temps de la caméra)
    t_ep: np.ndarray
    width: int
    height: int


@dataclass
class SampleInfo:
    token: str
    scene: str
    lidar_path: Path
    lidarseg_path: Path
    R_cs: np.ndarray       # lidar -> ego
    t_cs: np.ndarray
    R_ep: np.ndarray       # ego -> global (au temps du lidar)
    t_ep: np.ndarray
    cams: list[CamInfo]


class NuScenesLite:
    def __init__(self, root: str | Path, version: str = "v1.0-mini",
                 splits: dict[str, list[str]] | None = None):
        """`splits` : {"train": [noms de scènes], "val": [...]} ; par défaut le découpage de mini."""
        self.root = Path(root)
        self.splits = splits or MINI_SPLITS
        tdir = self.root / version
        if not tdir.is_dir():
            raise FileNotFoundError(f"{tdir} introuvable : vérifie data.nusc_root et data.version")

        def table(name):
            with open(tdir / f"{name}.json") as f:
                return {r["token"]: r for r in json.load(f)}

        self.scene = table("scene")
        self.sample = table("sample")
        # trainval : sample_data (1,3 Go) et ego_pose (0,6 Go) sont surtout des sweeps -> on ne garde
        # que les keyframes et leurs poses, pour tenir en mémoire.
        with open(tdir / "sample_data.json") as f:
            self.sample_data = {r["token"]: r for r in json.load(f) if r.get("is_key_frame", False)}
        self.calibrated_sensor = table("calibrated_sensor")
        needed = {sd["ego_pose_token"] for sd in self.sample_data.values()}
        with open(tdir / "ego_pose.json") as f:
            self.ego_pose = {r["token"]: r for r in json.load(f) if r["token"] in needed}
        self.sensor = table("sensor")
        self.category = table("category")
        lidarseg_file = tdir / "lidarseg.json"
        if not lidarseg_file.exists():
            raise FileNotFoundError(
                f"{lidarseg_file} manquant : décompresse nuScenes-lidarseg dans {self.root}")
        with open(lidarseg_file) as f:
            self.lidarseg = {r["sample_data_token"]: r for r in json.load(f)}

        # index lidarseg (0..31) -> classe benchmark (0..15) ou IGNORE
        self.label_map = np.full(256, IGNORE, dtype=np.uint8)
        for cat in self.category.values():
            if "index" not in cat:
                continue
            target = _GENERAL_TO_CHALLENGE.get(cat["name"])
            if target is not None:
                self.label_map[cat["index"]] = CLASS_NAMES.index(target)

        # sample_data clé : (sample_token, canal) -> enregistrement keyframe
        self._sd_by_sample: dict[tuple[str, str], dict] = {}
        for sd in self.sample_data.values():
            if not sd.get("is_key_frame", False):
                continue
            cs = self.calibrated_sensor[sd["calibrated_sensor_token"]]
            channel = self.sensor[cs["sensor_token"]]["channel"]
            self._sd_by_sample[(sd["sample_token"], channel)] = sd

    # ------------------------------------------------------------------
    def scene_samples(self, scene_name: str) -> list[str]:
        scene = next((s for s in self.scene.values() if s["name"] == scene_name), None)
        if scene is None:
            return []
        out, tok = [], scene["first_sample_token"]
        while tok:
            out.append(tok)
            tok = self.sample[tok]["next"]
        return out

    def split_samples(self, split: str) -> list[str]:
        tokens = []
        missing = [n for n in self.splits[split] if not any(s["name"] == n for s in self.scene.values())]
        if missing:
            raise ValueError(f"scènes absentes de {self.root}: {missing[:5]}…")
        for name in self.splits[split]:
            tokens += self.scene_samples(name)
        return tokens

    def info(self, sample_token: str) -> SampleInfo:
        sample = self.sample[sample_token]
        sd = self._sd_by_sample[(sample_token, "LIDAR_TOP")]
        cs = self.calibrated_sensor[sd["calibrated_sensor_token"]]
        ep = self.ego_pose[sd["ego_pose_token"]]
        R_cs, t_cs = _pose(cs)
        R_ep, t_ep = _pose(ep)
        cams = []
        for ch in CAMERAS:
            csd = self._sd_by_sample.get((sample_token, ch))
            if csd is None:
                continue
            ccs = self.calibrated_sensor[csd["calibrated_sensor_token"]]
            cep = self.ego_pose[csd["ego_pose_token"]]
            Rc, tc = _pose(ccs)
            Re, te = _pose(cep)
            cams.append(CamInfo(ch, self.root / csd["filename"],
                                np.asarray(ccs["camera_intrinsic"], dtype=np.float64),
                                Rc, tc, Re, te,
                                int(csd.get("width", 1600)), int(csd.get("height", 900))))
        scene_name = self.scene[sample["scene_token"]]["name"]
        return SampleInfo(sample_token, scene_name, self.root / sd["filename"],
                          self.root / self.lidarseg[sd["token"]]["filename"],
                          R_cs, t_cs, R_ep, t_ep, cams)

    def load_points(self, info: SampleInfo) -> np.ndarray:
        """(N, 4) : x, y, z, intensité dans le repère du LiDAR."""
        pts = np.fromfile(info.lidar_path, dtype=np.float32).reshape(-1, 5)
        return pts[:, :4].copy()

    def load_labels(self, info: SampleInfo) -> np.ndarray:
        raw = np.fromfile(info.lidarseg_path, dtype=np.uint8)
        return self.label_map[raw]


def project_to_camera(xyz_lidar: np.ndarray, info: SampleInfo, cam: CamInfo,
                      min_depth: float = 1.0):
    """Projette des points du repère LiDAR dans l'image `cam`.

    Retourne (u, v, mask) : coordonnées pixel (convention : centre du pixel i en u = i)
    et masque des points visibles (devant la caméra et dans l'image).
    """
    p = xyz_lidar.astype(np.float64).T                 # (3, N)
    p = info.R_cs @ p + info.t_cs[:, None]             # lidar -> ego(t_lidar)
    p = info.R_ep @ p + info.t_ep[:, None]             # ego -> global
    p = cam.R_ep.T @ (p - cam.t_ep[:, None])           # global -> ego(t_cam)
    p = cam.R_cs.T @ (p - cam.t_cs[:, None])           # ego -> caméra
    depth = p[2]
    uvw = cam.K @ p
    with np.errstate(divide="ignore", invalid="ignore"):
        u = uvw[0] / uvw[2]
        v = uvw[1] / uvw[2]
    mask = (depth > min_depth) & (u > 0.5) & (u < cam.width - 1.5) & (v > 0.5) & (v < cam.height - 1.5)
    return u, v, mask, depth


def visible_from_camera(u: np.ndarray, v: np.ndarray, depth: np.ndarray, mask: np.ndarray,
                        width: int, height: int, bin_px: int = 8, rel_tol: float = 0.10,
                        abs_tol: float = 0.5) -> np.ndarray:
    """Test d'occlusion par z-buffer grossier : le LiDAR (sur le toit) voit des points que la caméra
    (plus basse, décalée) ne voit pas, p. ex. le sol derrière une voiture. Sans ce test, ces points
    héritent des features DINOv2 de l'objet qui les cache. Un point est gardé s'il est à moins de
    `rel_tol`·z_min + `abs_tol` mètres du point le plus proche de sa case de `bin_px` pixels.
    (Anneaux LiDAR nuScenes espacés de ~29 px verticalement : le sol lointain n'est pas éliminé à tort.)"""
    idx = np.nonzero(mask)[0]
    vis = np.zeros_like(mask)
    if len(idx) == 0:
        return vis
    nbu = int(np.ceil(width / bin_px))
    cell = (v[idx] // bin_px).astype(np.int64) * nbu + (u[idx] // bin_px).astype(np.int64)
    zmin = np.full(cell.max() + 1, np.inf)
    np.minimum.at(zmin, cell, depth[idx])
    z = zmin[cell]
    vis[idx] = depth[idx] <= z * (1 + rel_tol) + abs_tol
    return vis
