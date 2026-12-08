#!/usr/bin/env bash
# Installation sur le serveur de la faculté (à lancer UNE fois, depuis la racine du projet)
#   bash scripts/setup_server.sh            # CUDA 12.6 par défaut
#   CUDA_TAG=cu128 bash scripts/setup_server.sh
set -euo pipefail
CUDA_TAG="${CUDA_TAG:-cu126}"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install "torch>=2.10" torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
pip install -r requirements.txt
echo
echo "OK. Active l'environnement à chaque session :  source .venv/bin/activate"
bash scripts/check_env.sh
