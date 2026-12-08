#!/usr/bin/env bash
# Vérifie GPU, torch, PTv3, accès DINOv2 et espace disque.
set -uo pipefail
echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "nvidia-smi indisponible"
echo "== torch =="
python - <<'EOF'
import torch
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU dispo:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "| bf16:", torch.cuda.is_bf16_supported())
EOF
echo "== PTv3 (forward + backward sur 40k points synthétiques) =="
python - <<'EOF'
import time, torch
from point_transformer_v3 import PointTransformerV3
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = PointTransformerV3.from_preset("ptv3", in_channels=69).to(dev).train()
n, side = 40000, 60
cells = torch.randperm(side ** 3)[:n]
g = torch.stack([cells // side ** 2, cells // side % side, cells % side], 1).int()
d = {"coord": (g.float() * 0.05).to(dev), "grid_coord": g.to(dev), "feat": torch.randn(n, 69, device=dev),
     "offset": torch.tensor([n], device=dev), "grid_size": 0.05}
for i in range(2):
    t = time.time()
    out = m(d)["feat"]
    out.float().mean().backward()
    if dev == "cuda":
        torch.cuda.synchronize()
    print(f"  itération {i}: {time.time() - t:.2f}s, sortie {tuple(out.shape)}")
if dev == "cuda":
    print(f"  mémoire max : {torch.cuda.max_memory_allocated() / 1e9:.1f} Go")
print("PTv3 OK")
EOF
echo "== DINOv2 via torch.hub (télécharge ~90 Mo la 1re fois) =="
python -c "import torch; m=torch.hub.load('facebookresearch/dinov2','dinov2_vits14'); print('DINOv2 OK')" \
  || echo "!! torch.hub bloqué : essaie --set dino.backend=hf (Hugging Face) dans preprocess"
echo "== disque =="
df -h . | tail -1
