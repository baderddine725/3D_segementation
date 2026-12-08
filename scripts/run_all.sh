#!/usr/bin/env bash
# Pipeline complet. À lancer DANS tmux (l'entraînement survit à la coupure SSH / fermeture de VS Code) :
#   tmux new -s a2d
#   bash scripts/run_all.sh 2>&1 | tee -a run_all.log
#   (Ctrl+B puis D pour détacher ; `tmux attach -t a2d` pour revenir)
#
# Reprise : relancer la même commande saute les runs qui ont déjà un results.json.
# Variables : NUSC=/chemin/nuscenes  EPOCHS=50  SEEDS="0 1 2"
set -euo pipefail
NUSC="${NUSC:-${HOME}/data/nuscenes}"
EPOCHS="${EPOCHS:-50}"
SEEDS="${SEEDS:-0 1 2}"
COMMON="data.nusc_root=${NUSC} train.epochs=${EPOCHS}"
[ -d .venv ] && source .venv/bin/activate

# entraîne + évalue un run, sauf s'il est déjà terminé
run_one() {   # run_one <dossier du run> <surcharges...>
  local run=$1; shift
  if [ -f "${run}/results.json" ]; then
    echo "--- ${run} déjà évalué, on saute"
    return
  fi
  # jusqu'à 3 tentatives : un processus tué de l'extérieur reprend depuis last.pt (train.resume)
  local attempt
  for attempt in 1 2 3; do
    if python train.py --set "$@"; then break; fi
    if [ "${attempt}" = 3 ]; then echo "!!! ${run} : échec après 3 tentatives"; return 1; fi
    echo "!!! ${run} : train.py a échoué (tentative ${attempt}), reprise dans 30 s — $(date)"
    sleep 30
  done
  python evaluate.py --run "${run}"
}

echo "### 1/5 prétraitement (DINOv2 + projection) — $(date)"
python tools/preprocess.py --set ${COMMON}

echo "### 2/5 figure ACP DINOv2"
python tools/viz_dino_pca.py --index 0 --out figures
python tools/viz_dino_pca.py --index 40 --out figures || true

echo "### 3/5 sonde MLP (niveau 1, quelques minutes) — $(date)"
for mode in lidar concat_fov; do
  run_one runs/mlp_${mode}_s0 ${COMMON} model.backbone=mlp model.mode=${mode} train.epochs=15 train.batch_size=8
done

echo "### 4/5 PTv3 : toutes les variantes seed par seed (résultats exploitables dès la fin du seed 0)"
for seed in ${SEEDS}; do
  for spec in "lidar 0.0" "concat 0.0" "concat_fov 0.2" "gated 0.2"; do
    set -- ${spec}
    mode=$1; md=$2
    suffix=""
    if [ "${md}" != "0.0" ]; then suffix="_md${md}"; fi   # (un `$( [ … ] && echo )` tuait le script sous set -e)
    echo "--- ptv3 ${mode} md=${md} seed=${seed} — $(date)"
    run_one runs/ptv3_${mode}${suffix}_s${seed} ${COMMON} model.backbone=ptv3 model.mode=${mode} \
            model.modality_dropout=${md} train.seed=${seed}
    python tools/make_figures.py --runs runs --out figures --cache cache   # figures à jour au fil de l'eau
  done
done

echo "### 5/5 figures finales — $(date)"
python tools/make_figures.py --runs runs --out figures --cache cache
echo "Terminé. Tableau : figures/results.md"
