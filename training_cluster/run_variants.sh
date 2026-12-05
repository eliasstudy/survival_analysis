#!/usr/bin/env bash
# Mehrere Config-Varianten eines Modells nacheinander mit run_cluster.sh trainieren (je 3 Kohorten x 5 Folds auf bs200-bs203).
# Laeuft auf bs200 in tmux:
#   tmux new -d -s v3_cluster "bash /loctmp/mue37538/cluster_v3_fusion/run_variants.sh"
#   tail -f /loctmp/mue37538/cluster_v3_fusion/logs/variants.log           (Ueberblick)
#   tail -f /loctmp/mue37538/cluster_v3_fusion/variants/<Name>/logs/progress.log   (Details einer Variante)
# Neustart mit demselben Befehl: fertige Varianten (variants/<Name>/DONE) werden uebersprungen, eine abgebrochene Variante
# setzt run_cluster.sh fort. Bricht bei der ersten fehlgeschlagenen Variante ab.
# MODEL und VARIANTS lassen sich ueberschreiben, EPOCHS/PLAN werden an run_cluster.sh durchgereicht (Tests).
set -uo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
export MODEL=${MODEL:-mcat_bidirectional_pathways_fusion}
# Name:Config-Overrides. Basis ist immer die Config im Notebook (both, Gated Residual p2g, kein g2p-Gate).
VARIANTS=${VARIANTS:-"aux:fusion=concat,aux_loss_weight=0.3,modality_dropout=0.0
late:fusion=late_gated,aux_loss_weight=0.0,modality_dropout=0.0
moddrop:fusion=concat,aux_loss_weight=0.0,modality_dropout=0.2
all:fusion=late_gated,aux_loss_weight=0.3,modality_dropout=0.2"}

mkdir -p "$ROOT/logs"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$ROOT/logs/variants.log"; }
log "Start $MODEL | Varianten: $(for v in $VARIANTS; do echo -n "${v%%:*} "; done)"
for v in $VARIANTS; do
    name=${v%%:*} set=${v#*:}
    if [[ -e $ROOT/variants/$name/DONE ]]; then log "$name bereits fertig, uebersprungen"; continue; fi
    log "START $name ($set)"
    VARIANT=$name SET=$set bash "$ROOT/run_cluster.sh"
    rc=$?
    if [[ $rc -ne 0 ]]; then
        log "FEHLER $name (Exit-Code $rc) | Details: $ROOT/variants/$name/logs/progress.log"
        exit 1
    fi
    touch "$ROOT/variants/$name/DONE"
    log "FERTIG $name | $(grep -h 'OK    5-Fold' "$ROOT/variants/$name/logs/progress.log" | sed 's/.*(\(TCGA-[A-Z]*\)) - C-Index (letzte Epoche): \([0-9.]* ± [0-9.]*\).*/\1 \2/' | tr '\n' ';')"
done
log "ALLE VARIANTEN FERTIG | Runs: $ROOT/models/$MODEL/runs/"
