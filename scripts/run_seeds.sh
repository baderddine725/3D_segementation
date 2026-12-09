#!/usr/bin/env bash
# Seeds 1–2 des runs 85 scènes (A et C) + concat_fov md0.5 seed 0 — reprenable, ne modifie pas runs/ ni les runs seed 0 :
#   tmux new -s a2d_seeds "bash scripts/run_forever.sh scripts/run_seeds.sh run_seeds.log"
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && source .venv/bin/activate
FULL="${FULL:-${HOME}/data/nuscenes_full}"
SPLITS=configs/splits_scale_85_25.json

free_gpu_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

wait_gpu() {   # wait_gpu <Mo libres requis> <raison> : attend sans planter si la carte partagée est pleine
  local need=$1 why=$2 n=0
  while [ "$(free_gpu_mb)" -lt "${need}" ]; do
    if [ $((n % 20)) = 0 ]; then
      echo "... GPU : $(free_gpu_mb) Mo libres < ${need} Mo requis (${why}) — j'attends — $(date)"
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while IFS=, read -r p m; do
        echo "    $(ps -o user= -p "$p" 2>/dev/null | tr -d ' ') pid ${p}:${m}"; done
    fi
    n=$((n + 1)); sleep 30
  done
}

train_eval() {   # train_eval <dossier du run> <Mo GPU requis> <surcharges...> ; sauté si déjà évalué
  local run=$1 need=$2; shift 2
  if [ -f "${run}/results.json" ]; then echo "--- ${run} déjà évalué, on saute"; return; fi
  local attempt
  for attempt in 1 2 3; do
    wait_gpu "${need}" "${run}"
    echo "--- train ${run} (tentative ${attempt}) — $(date)"
    if python train.py --set "$@"; then break; fi
    if [ "${attempt}" = 3 ]; then echo "!!! ${run} : échec après 3 tentatives"; return 1; fi
    sleep 30
  done
  wait_gpu 3000 "évaluation ${run}"
  python evaluate.py --run "${run}"
}


SCALE="data.nusc_root=${FULL} data.version=v1.0-trainval data.cache_dir=cache_trainval data.split_file=${SPLITS}"
n_cached=$( (ls cache_trainval/samples 2>/dev/null || true) | wc -l)
if [ "${n_cached}" -lt 4418 ]; then echo "!!! cache_trainval incomplet (${n_cached}/4418)"; exit 3; fi
# même batch que les runs seed 0 (figé dans runs_scale/settings.json)
BS=$(python -c "import json; print(json.load(open('runs_scale/settings.json'))['batch_size'])")
NEED=$([ "${BS}" = 4 ] && echo 13500 || echo 8000)
echo "### seeds 1–2, 85 scènes, batch_size=${BS} — $(date)"
for s in 1 2; do
  COMMON="${SCALE} model.backbone=ptv3 train.seed=${s} train.epochs=25 train.eval_every=5 \
    train.batch_size=${BS} train.out_dir=runs_scale"
  train_eval "runs_scale/ptv3_lidar_s${s}" "${NEED}" ${COMMON} model.mode=lidar model.modality_dropout=0.0
  train_eval "runs_scale/ptv3_concat_fov_md0.2_s${s}" "${NEED}" ${COMMON} model.mode=concat_fov \
    model.modality_dropout=0.2
done
# p = 0.5 à 85 scènes (seed 0) : robustesse caméras coupées
COMMON="${SCALE} model.backbone=ptv3 train.seed=0 train.epochs=25 train.eval_every=5 \
  train.batch_size=${BS} train.out_dir=runs_scale"
train_eval runs_scale/ptv3_concat_fov_md0.5_s0 "${NEED}" ${COMMON} model.mode=concat_fov model.modality_dropout=0.5
python tools/fig_md_sweep.py --point 0.2=runs_scale/ptv3_concat_fov_md0.2_s0 \
  --point 0.5=runs_scale/ptv3_concat_fov_md0.5_s0 --lidar runs_scale/ptv3_lidar_s0 \
  --out figures_scale_mdsweep --label "85 sc. train / 25 sc. val, seed 0"
python tools/make_figures.py --runs runs_scale --out figures_scale --cache cache_trainval
python tools/compare_scale.py --mini evals_range --scale runs_scale --out figures_scale
echo "Terminé — $(date)"
