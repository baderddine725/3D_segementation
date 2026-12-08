#!/usr/bin/env bash
# Expériences suivantes (ne modifie PAS runs/ ni cache/) — reprenables, à lancer sous supervision :
#   tmux new -s a2d_next "bash scripts/run_forever.sh scripts/run_next.sh run_next.log"
#
#  1. évaluation par tranche de distance des 12 runs PTv3 + 2 MLP existants -> evals_range/, figures_range/
#  2. balayage modality dropout (concat_fov, mini, seed 0, p=0.0 et 0.5)  -> runs_mdsweep/, figures_mdsweep/
#  3. échelle : 85 scènes train / 25 val de trainval (découpage officiel)  -> cache_trainval/, runs_scale/,
#     figures_scale/ (+ tableau combiné mini vs 85 scènes)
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

# ---------------------------------------------------------------- 1. tranches de distance
echo "### 1/3 évaluation par distance des runs existants — $(date)"
mkdir -p evals_range
for run in runs/ptv3_* runs/mlp_*; do
  name=$(basename "${run}")
  if [ -f "evals_range/${name}/results.json" ]; then continue; fi
  wait_gpu 3000 "évaluation ${name}"
  python evaluate.py --run "${run}" --out "evals_range/${name}"
done
python tools/make_figures.py --runs evals_range --out figures_range --cache cache

# ---------------------------------------------------------------- 2. balayage modality dropout
echo "### 2/3 balayage modality dropout (concat_fov, mini, seed 0) — $(date)"
# batch 4 comme les runs mini existants (p=0.2) : on attend ~13,5 Go libres plutôt que de changer le protocole
for p in 0.0 0.5; do
  train_eval "runs_mdsweep/ptv3_concat_fov_md${p}_s0" 13500 \
    model.backbone=ptv3 model.mode=concat_fov model.modality_dropout=${p} train.seed=0 \
    train.out_dir=runs_mdsweep train.run_name=ptv3_concat_fov_md${p}_s0
done
python tools/fig_md_sweep.py \
  --point 0.0=runs_mdsweep/ptv3_concat_fov_md0.0_s0 \
  --point 0.2=evals_range/ptv3_concat_fov_md0.2_s0 \
  --point 0.5=runs_mdsweep/ptv3_concat_fov_md0.5_s0 \
  --lidar evals_range/ptv3_lidar_s0 --out figures_mdsweep

# ---------------------------------------------------------------- 3. échelle (85 / 25 scènes)
echo "### 3/3 échelle : 85 scènes train / 25 val (trainval) — $(date)"
if [ ! -f "${SPLITS}" ]; then
  "${HOME}/miniconda3/envs/fusion/bin/python" tools/make_scale_splits.py --nusc_root "${FULL}" --out "${SPLITS}"
fi
SCALE="data.nusc_root=${FULL} data.version=v1.0-trainval data.cache_dir=cache_trainval data.split_file=${SPLITS}"

# disque : ~8,6 Mo/échantillon × 4418 ≈ 38 Go ; on exige 60 Go libres si le cache n'est pas complet
n_cached=$( (ls cache_trainval/samples 2>/dev/null || true) | wc -l)
if [ "${n_cached}" -lt 4418 ]; then
  free_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  need_gb=$(( 60 * (4418 - n_cached) / 4418 + 5 ))
  echo "--- disque : ${free_gb} Go libres, ${n_cached}/4418 échantillons en cache, ~${need_gb} Go requis"
  if [ "${free_gb}" -lt "${need_gb}" ]; then echo "!!! pas assez de disque"; exit 3; fi
fi
wait_gpu 3000 "prétraitement DINOv2"
python tools/preprocess.py --set ${SCALE}
du -sh cache_trainval

# batch : choisi UNE fois selon la mémoire GPU libre, puis figé (les deux runs et les reprises l'utilisent)
mkdir -p runs_scale
if [ ! -f runs_scale/settings.json ]; then
  while true; do
    f=$(free_gpu_mb)
    if [ "${f}" -ge 13500 ]; then BS=4; break; fi
    if [ "${f}" -ge 8000 ]; then BS=2; break; fi
    wait_gpu 8000 "choix du batch (échelle)"
  done
  echo "{\"batch_size\": ${BS}, \"gpu_free_mb_at_choice\": ${f}, \"date\": \"$(date -Is)\"}" > runs_scale/settings.json
fi
BS=$(python -c "import json; print(json.load(open('runs_scale/settings.json'))['batch_size'])")
NEED=$([ "${BS}" = 4 ] && echo 13500 || echo 8000)
echo "--- échelle : batch_size=${BS} (figé dans runs_scale/settings.json)"
COMMON_SCALE="${SCALE} model.backbone=ptv3 train.seed=0 train.epochs=25 train.eval_every=5 \
  train.batch_size=${BS} train.out_dir=runs_scale"
train_eval runs_scale/ptv3_lidar_s0 "${NEED}" ${COMMON_SCALE} model.mode=lidar model.modality_dropout=0.0
train_eval runs_scale/ptv3_concat_fov_md0.2_s0 "${NEED}" ${COMMON_SCALE} model.mode=concat_fov \
  model.modality_dropout=0.2
python tools/make_figures.py --runs runs_scale --out figures_scale --cache cache_trainval
python tools/compare_scale.py --mini evals_range --scale runs_scale --out figures_scale
echo "Terminé — $(date)"
