#!/usr/bin/env bash
# Kopiert Trainingsnotebook, Architektur-Notebook und die Cluster-Skripte auf alle Workstations (lokal ausfuehren).
#   bash training_cluster/deploy.sh [ROOT]        Standard-ROOT: /loctmp/mue37538/cluster_v2_pathways
# Anderes Modell ueber Umgebungsvariablen (Standard = v2):
#   MODEL=mcat_bidirectional_pathways_fusion \
#   ARCH=own_models_architecture/mcat_bidirectional_pathways_v3_fusion/mcat_bidirectional_pathways_fusion_coattention.ipynb \
#   bash training_cluster/deploy.sh /loctmp/mue37538/cluster_v3_fusion
# Aufbau auf jedem Rechner (wie auf dem Server: das Notebook findet das Modell unter ../../own_models/):
#   ROOT/models/<MODEL>/<MODEL>.ipynb
#   ROOT/own_models/<Architektur-Notebook>
#   ROOT/cluster_job.py, job.sh, run_cluster.sh, run_variants.sh
# Nicht waehrend eines Laufs ausfuehren: der Merge am Ende fuehrt das Notebook erneut aus (wird per sha256 geprueft).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=${1:-/loctmp/mue37538/cluster_v2_pathways}
HOSTS=${HOSTS:-"bs200 bs201 bs202 bs203"}
MODEL=${MODEL:-mcat_bidirectional_pathways}
ARCH=${ARCH:-own_models_architecture/mcat_bidirectional_pathways_v2/mcat_bidirectional_pathways_coattention.ipynb}
FILES=(models_training_notebooks/$MODEL/$MODEL.ipynb "$ARCH"
       training_cluster/cluster_job.py training_cluster/job.sh training_cluster/run_cluster.sh training_cluster/run_variants.sh)
for f in "${FILES[@]}"; do [[ -s $f ]] || { echo "fehlt: $f"; exit 1; }; done
export RSYNC_RSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
for h in $HOSTS; do
    ssh -o BatchMode=yes "$h" "mkdir -p $ROOT/models/$MODEL $ROOT/own_models"
    rsync -t "${FILES[0]}" "$h:$ROOT/models/$MODEL/"
    rsync -t "${FILES[1]}" "$h:$ROOT/own_models/"
    rsync -t "${FILES[@]:2}" "$h:$ROOT/"
    echo "$h: $(ssh -o BatchMode=yes "$h" "cd $ROOT && md5sum models/$MODEL/$MODEL.ipynb own_models/${ARCH##*/} cluster_job.py job.sh run_cluster.sh run_variants.sh | cut -c1-8 | tr '\n' ' '")"
done
echo "lokal: $(md5sum "${FILES[@]}" 2>/dev/null | cut -c1-8 | tr '\n' ' ' || md5 -q "${FILES[@]}" | cut -c1-8 | tr '\n' ' ')"
