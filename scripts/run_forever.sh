#!/usr/bin/env bash
# Superviseur : relance un script de pipeline jusqu'à ce qu'il se termine sans erreur (max 50 fois).
# Sûr car tout est reprenable : runs évalués sautés, entraînement repris depuis last.pt.
# Utile sur un serveur partagé où des processus GPU sont tués de l'extérieur (SIGKILL).
#   tmux new -s a2d      "bash scripts/run_forever.sh"                                 # run_all.sh
#   tmux new -s a2d_next "bash scripts/run_forever.sh scripts/run_next.sh run_next.log"
cd "$(dirname "$0")/.."
SCRIPT="${1:-scripts/run_all.sh}"
LOG="${2:-run_all.log}"
for i in $(seq 1 50); do
  echo "===== ${SCRIPT}, lancement ${i} — $(date)" | tee -a "${LOG}"
  bash "${SCRIPT}" 2>&1 | tee -a "${LOG}"
  code=${PIPESTATUS[0]}
  if [ "${code}" = 0 ]; then echo "PIPELINE_EXIT=0" | tee -a "${LOG}"; exit 0; fi
  if [ "${code}" = 3 ]; then echo "PIPELINE_EXIT=3 (disque insuffisant, pas de relance)" | tee -a "${LOG}"; exit 3; fi
  echo "!!! ${SCRIPT} sorti avec le code ${code} — relance dans 60 s — $(date)" | tee -a "${LOG}"
  sleep 60
done
echo "PIPELINE_EXIT=abandon après 50 relances" | tee -a "${LOG}"
exit 1
