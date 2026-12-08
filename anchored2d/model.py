"""Segmenteur « Anchored by 2D » : PTv3 (ou MLP par point) + fusion des features DINOv2.

Modes (mêmes données, même backbone, même budget) :
  lidar      : xyz + intensité                                     (référence, run A)
  concat     : xyz + intensité + proj(DINOv2)  — fusion précoce     (run B)
  concat_fov : idem + drapeau « vu par une caméra »                 (run C)
  gated      : LiDAR seul dans PTv3, puis ajout porté par une porte
               f + sigmoid(W[f, g, fov]) * g  — fusion tardive      (variante)
"""
from __future__ import annotations

import torch
import torch.nn as nn

MODES = ("lidar", "concat", "concat_fov", "gated")


class DinoProj(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, x):
        return self.net(x)


class MLPBackbone(nn.Module):
    """Sonde par point (niveau 1) : aucun contexte spatial, isole l'apport de l'information par point."""

    def __init__(self, in_ch: int, out_ch: int = 64, hidden: int = 256):
        super().__init__()
        self.out_channels = out_ch
        self.net = nn.Sequential(
            nn.Linear(in_ch, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_ch), nn.LayerNorm(out_ch), nn.GELU())

    def forward(self, batch, feat):
        return self.net(feat)


class PTv3Backbone(nn.Module):
    def __init__(self, in_ch: int, drop_path: float = 0.3):
        super().__init__()
        from point_transformer_v3 import PointTransformerV3
        # architecture « ptv3 » (recette Pointcept2) entraînée de zéro ; profondeur de sérialisation
        # fixe = 15 bits/axe -> jusqu'à 32768 voxels/axe (largement assez à 5 cm pour nuScenes)
        self.net = PointTransformerV3.from_preset("ptv3", in_channels=in_ch, drop_path=drop_path)
        self.out_channels = self.net.out_channels

    def forward(self, batch, feat):
        out = self.net({"coord": batch["coord"], "grid_coord": batch["grid_coord"],
                        "feat": feat, "offset": batch["offset"], "grid_size": batch["grid_size"]})
        return out["feat"].float()


class FusionSegmentor(nn.Module):
    def __init__(self, num_classes: int, dino_dim: int, mode: str = "lidar", backbone: str = "ptv3",
                 dino_proj_dim: int = 64, drop_path: float = 0.3, modality_dropout: float = 0.0):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} inconnu ; choix : {MODES}")
        self.mode, self.modality_dropout = mode, modality_dropout
        base_in = 4                                    # xyz + intensité
        in_ch = base_in
        if mode in ("concat", "concat_fov", "gated"):
            self.dino_proj = DinoProj(dino_dim, dino_proj_dim)
        if mode == "concat":
            in_ch += dino_proj_dim
        elif mode == "concat_fov":
            in_ch += dino_proj_dim + 1
        if backbone == "ptv3":
            self.backbone = PTv3Backbone(in_ch, drop_path)
        elif backbone == "mlp":
            self.backbone = MLPBackbone(in_ch)
        else:
            raise ValueError(f"backbone {backbone!r} inconnu (ptv3 | mlp)")
        c = self.backbone.out_channels
        if mode == "gated":
            self.gate = nn.Sequential(nn.Linear(c + dino_proj_dim + 1, c), nn.Sigmoid())
            self.g_to_c = nn.Linear(dino_proj_dim, c, bias=False)  # g = 0 hors champ -> apport nul
        self.head = nn.Linear(c, num_classes)

    def _camera_inputs(self, batch, drop_cameras: bool):
        dino, fov = batch["dino"], batch["fov"]
        if drop_cameras:
            return torch.zeros_like(dino), torch.zeros_like(fov)
        if self.training and self.modality_dropout > 0:
            # coupe toutes les caméras d'un échantillon entier avec probabilité p
            off = batch["offset"]
            starts = torch.cat([off.new_zeros(1), off[:-1]])
            keep = torch.ones_like(fov)
            for s, e in zip(starts.tolist(), off.tolist()):
                if torch.rand(()) < self.modality_dropout:
                    keep[s:e] = 0
            return dino * keep, fov * keep
        return dino, fov

    def forward(self, batch, drop_cameras: bool = False):
        # xyz dans le repère du LiDAR (déjà centré sur le capteur), /50 m pour rester ~[-1, 1]
        # (le backbone voit aussi grid_coord)
        geo = torch.cat([batch["coord"] / 50.0, batch["strength"]], dim=1)
        if self.mode == "lidar":
            return self.head(self.backbone(batch, geo))
        dino, fov = self._camera_inputs(batch, drop_cameras)
        g = self.dino_proj(dino) * fov                  # zéro exact pour les points hors champ
        if self.mode == "concat":
            feat = torch.cat([geo, g], dim=1)
        elif self.mode == "concat_fov":
            feat = torch.cat([geo, g, fov], dim=1)
        else:  # gated
            f = self.backbone(batch, geo)
            alpha = self.gate(torch.cat([f, g, fov], dim=1))
            return self.head(f + alpha * self.g_to_c(g))
        return self.head(self.backbone(batch, feat))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
