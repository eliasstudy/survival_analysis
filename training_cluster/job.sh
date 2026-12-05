#!/usr/bin/env bash
# Ein Trainings-Job dieses Rechners (einige Folds einer Kohorte). Wird von run_cluster.sh in einer tmux-Session gestartet.
# Aufruf: bash job.sh <KOHORTE> <FOLDS> <STAMP> [EPOCHEN]      z.B.  bash job.sh TCGA-KIRC 0,1 20261205_120000
# Log: <STATE>/logs/<JOB>.log, am Ende <STATE>/status/<JOB>.rc mit dem Exit-Code. <JOB> = Kohorte ohne "TCGA-" + Folds, z.B. KIRC_f01.
# Umgebungsvariablen (setzt run_cluster.sh): MODEL (Ordner/Notebook unter models/, Standard mcat_bidirectional_pathways),
# VARIANT (Name der Variante, STATE = ROOT/variants/<VARIANT>, ohne VARIANT = ROOT), SET (Config-Overrides fuer cluster_job.py --set)
set -u
ROOT=$(cd "$(dirname "$0")" && pwd)
cohort=$1 folds=$2 stamp=$3 epochs=${4:-}
MODEL=${MODEL:-mcat_bidirectional_pathways}
VARIANT=${VARIANT:-}
SET=${SET:-}
STATE=$ROOT${VARIANT:+/variants/$VARIANT}
job=${cohort#TCGA-}_f${folds//,/}
model_dir=$ROOT/models/$MODEL
mkdir -p "$STATE/logs" "$STATE/status"
rm -f "$STATE/status/$job.rc"
exec > "$STATE/logs/$job.log" 2>&1

finish() { echo "$1" > "$STATE/status/$job.rc.tmp" && mv "$STATE/status/$job.rc.tmp" "$STATE/status/$job.rc"; exit "$1"; }

echo "[$(date '+%F %T')] $(hostname -s): $MODEL${VARIANT:+ (Variante $VARIANT: $SET)}, $cohort, Folds $folds, Zeitstempel $stamp${epochs:+, TEST mit $epochs Epoche(n)}"
# Reste eines frueheren Versuchs dieser Folds entfernen (das Notebook haengt an fold_<k>.log an, statt es zu ersetzen)
for k in ${folds//,/ }; do
    rm -f "$model_dir/runs/$cohort"_*_"$stamp/fold_$k.log" \
          "$model_dir/runs/$cohort"_*_"$stamp/checkpoints/last_model_fold_$k.pt" \
          "$ROOT/fold_results/$cohort"_*_"$stamp/fold_$k.pkl"
done
cd "$model_dir" || finish 1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
/loctmp/mue37538/miniconda3/envs/mcat/bin/python -u "$ROOT/cluster_job.py" train --notebook "$MODEL.ipynb" \
    --cohort "$cohort" --folds "$folds" --stamp "$stamp" ${epochs:+--epochs "$epochs"} ${SET:+--set "$SET"}
rc=$?
echo "[$(date '+%F %T')] Exit-Code $rc"
finish "$rc"
