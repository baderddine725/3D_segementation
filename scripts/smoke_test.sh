#!/usr/bin/env bash
# Test de bout en bout sur un faux nuScenes synthétique (~2 min sur GPU).
# À lancer AVANT le vrai jeu de données pour vérifier l'installation.
set -euo pipefail
[ -d .venv ] && source .venv/bin/activate
T=/tmp/a2d_smoke
rm -rf ${T}
python tools/make_fake_nuscenes.py --out ${T}/nusc
python tools/preprocess.py --set data.nusc_root=${T}/nusc data.cache_dir=${T}/cache dino.backend=dummy
C="data.cache_dir=${T}/cache data.num_workers=0 train.batch_size=2 train.epochs=2 train.eval_every=1 train.out_dir=${T}/runs"
for mode in lidar concat_fov gated; do
  python train.py --set ${C} model.backbone=ptv3 model.mode=${mode} model.modality_dropout=0.3 train.run_name=ptv3_${mode}_s0
  python evaluate.py --run ${T}/runs/ptv3_${mode}_s0 --save_preds 0 1
done
python tools/make_figures.py --runs ${T}/runs --out ${T}/figures --cache ${T}/cache
python tools/viz_dino_pca.py --cache ${T}/cache --out ${T}/figures
echo "SMOKE TEST OK — figures dans ${T}/figures (les chiffres n'ont aucun sens : données synthétiques)"
