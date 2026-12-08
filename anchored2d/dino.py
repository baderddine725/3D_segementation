"""Extracteur de cartes de features DINOv2 (gelé) pour les images des caméras."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

_HF_NAMES = {
    "dinov2_vits14": "facebook/dinov2-small",
    "dinov2_vitb14": "facebook/dinov2-base",
    "dinov2_vitl14": "facebook/dinov2-large",
}
_DIMS = {"dinov2_vits14": 384, "dinov2_vitb14": 768, "dinov2_vitl14": 1024}
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DinoExtractor:
    """`extract(images)` : liste d'images uint8 (H, W, 3) déjà redimensionnées à (image_h, image_w)
    -> tenseur float16 (B, C, image_h/14, image_w/14) sur le CPU."""

    def __init__(self, backend: str, model: str, image_h: int, image_w: int, device: str):
        if image_h % 14 or image_w % 14:
            raise ValueError("image_h et image_w doivent être des multiples de 14 (patch DINOv2)")
        self.backend, self.name = backend, model
        self.h, self.w = image_h // 14, image_w // 14
        self.device = torch.device(device)
        self.dim = _DIMS.get(model, 384)
        if backend == "hub":
            self.net = torch.hub.load("facebookresearch/dinov2", model).eval().to(self.device)
        elif backend == "hf":
            from transformers import AutoModel
            self.net = AutoModel.from_pretrained(_HF_NAMES[model]).eval().to(self.device)
        elif backend == "dummy":
            # Uniquement pour les tests : features déterministes dépendant de la couleur locale.
            g = torch.Generator().manual_seed(0)
            self.proj = torch.randn(3, self.dim, generator=g)
            self.net = None
        else:
            raise ValueError(f"backend DINOv2 inconnu : {backend}")

    @torch.inference_mode()
    def extract(self, images: list[np.ndarray]) -> torch.Tensor:
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0
        if self.backend == "dummy":
            pooled = F.avg_pool2d(x, 14)                                  # (B, 3, h, w)
            f = torch.einsum("bchw,cd->bdhw", pooled, self.proj)
            return torch.sin(3 * f).half()
        x = ((x - _MEAN) / _STD).to(self.device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        with torch.autocast(self.device.type, dtype=dtype, enabled=self.device.type == "cuda"):
            if self.backend == "hub":
                tokens = self.net.forward_features(x)["x_norm_patchtokens"]   # (B, h*w, C)
            else:
                tokens = self.net(pixel_values=x).last_hidden_state[:, 1:]    # retire le CLS
        b = tokens.shape[0]
        fmap = tokens.reshape(b, self.h, self.w, -1).permute(0, 3, 1, 2)
        return fmap.half().cpu()
