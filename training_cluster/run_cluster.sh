#!/usr/bin/env bash
# Verteiltes Training eines Trainingsnotebooks (3 Kohorten x 5 Folds) auf bs200-bs203. Standard: mcat_bidirectional_pathways.ipynb.
# Laeuft auf einem der vier Rechner (Koordinator, sammelt am Ende alle Runs; bs201 hat am meisten Platz in /loctmp)
# und ueberlebt SSH-Abbrueche. Der Koordinator braucht SSH ohne Passwort zu allen Rechnern (gemeinsames ~/.ssh/known_hosts):
#   tmux new -d -s v2_cluster "bash /loctmp/mue37538/cluster_v2_pathways/run_cluster.sh"
#   tail -f /loctmp/mue37538/cluster_v2_pathways/logs/progress.log
# Andere Modelle / Varianten ueber Umgebungsvariablen (mehrere Varianten nacheinander: run_variants.sh):
#   MODEL=<Ordner unter models/, Notebook <MODEL>.ipynb>  VARIANT=<Name>  SET=<KEY=WERT[,KEY=WERT], Config-Overrides>
#   Mit VARIANT liegen Log, Status und STAMP unter ROOT/variants/<VARIANT>/ (STATE), sonst direkt unter ROOT.
#
# Ablauf
#   1. Pro Eintrag in PLAN startet job.sh auf dem Rechner in einer tmux-Session <Ordnername>-[<VARIANT>-]<JOB> (cluster_job.py train).
#   2. Warten, bis alle Jobs einen Exit-Code in STATE/status/<JOB>.rc geschrieben haben. Alle 5 Minuten Fortschritt ins Log.
#   3. Pruefen, dass alle Rechner dasselbe Notebook und dieselbe Kohorte, dieselben Folds und Pathways hatten (sha256 der
#      Notebooks, md5 von config.json, dataset_splits.csv und pathways.json bzw. families.json). Danach Run-Ordner, Fold-Ergebnisse und
#      Logs auf diesen Rechner holen.
#   4. Pro Kohorte cluster_job.py merge. Der Run-Ordner sieht danach aus wie nach einem normalen Notebook-Lauf.
# Neustart mit demselben Befehl: der Zeitstempel steht in STATE/STAMP. Fertige Jobs (Exit-Code 0) und Merges werden
# uebersprungen, laufende Jobs nicht neu gestartet. Fuer einen ganz neuen Lauf STATE/STAMP loeschen.
# Mehrere Varianten gleichzeitig: im Abstand von >= 2 s starten (eigener STAMP je Variante, sonst kollidieren Run-Ordner).
# Test in einem eigenen Ordner: EPOCHS=1 PLAN="bs200:TCGA-KIRP:0 bs201:TCGA-KIRP:1,2" bash run_cluster.sh
set -uo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
PY=/loctmp/mue37538/miniconda3/envs/mcat/bin/python
MODEL=${MODEL:-mcat_bidirectional_pathways}
VARIANT=${VARIANT:-}
SET=${SET:-}
[[ $VARIANT =~ ^[A-Za-z0-9_-]*$ ]] || { echo "VARIANT darf nur Buchstaben, Ziffern, _ und - enthalten"; exit 1; }
[[ $SET =~ ^[A-Za-z0-9_.,=-]*$ ]] || { echo "SET darf keine Leerzeichen oder Anfuehrungszeichen enthalten"; exit 1; }
MODEL_DIR=$ROOT/models/$MODEL
STATE=$ROOT${VARIANT:+/variants/$VARIANT}
HERE=$(hostname -s)
SP=${ROOT##*/}${VARIANT:+-$VARIANT}   # Praefix der tmux-Sessions, z.B. cluster_v2_pathways-KIRC_f01
export RSYNC_RSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
EPOCHS=${EPOCHS:-}   # nur fuer Tests, sonst gilt die Config im Notebook
# Rechner:Kohorte:Folds. Verteilt nach Kohortengroesse (GBMLGG 568, KIRC 343, KIRP 259 Patienten), damit alle vier
# Rechner etwa gleich viel zu tun haben. Die Folds eines Eintrags laufen wie im Notebook parallel auf der GPU.
PLAN=${PLAN:-"bs200:TCGA-GBMLGG:0,4 bs200:TCGA-KIRP:4
bs201:TCGA-GBMLGG:1 bs201:TCGA-KIRC:0,1 bs201:TCGA-KIRP:0
bs202:TCGA-GBMLGG:2 bs202:TCGA-KIRC:2,3 bs202:TCGA-KIRP:1
bs203:TCGA-GBMLGG:3 bs203:TCGA-KIRC:4 bs203:TCGA-KIRP:2,3"}
COHORTS=$(for e in $PLAN; do cut -d: -f2 <<<"$e"; done | sort -u)

[[ -s $MODEL_DIR/$MODEL.ipynb ]] || { echo "Notebook $MODEL_DIR/$MODEL.ipynb fehlt (deploy.sh)"; exit 1; }
mkdir -p "$STATE/logs" "$STATE/status" "$ROOT/fold_results" "$MODEL_DIR/runs"
[[ -s $STATE/STAMP ]] || date +%Y%m%d_%H%M%S > "$STATE/STAMP"
STAMP=$(<"$STATE/STAMP")

log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATE/logs/progress.log"; }
on() {  # Befehl auf Rechner $1 mit bash ausfuehren (auf diesem Rechner ohne SSH)
    local h=$1; shift
    if [[ $h == "$HERE" ]]; then
        env -u TMUX bash -s <<<"$*"
    else
        ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$h" bash -s <<<"$*"
    fi
}
jobname() { echo "${1#TCGA-}_f${2//,/}"; }   # TCGA-KIRC 0,1 -> KIRC_f01
state() {  # running | <Exit-Code> | dead (gestartet, aber ohne Exit-Code beendet) | new
    on "$1" "if tmux has-session -t =$SP-$2 2>/dev/null; then echo running
             elif [[ -s $STATE/status/$2.rc ]]; then cat $STATE/status/$2.rc
             elif [[ -e $STATE/logs/$2.log ]]; then echo dead
             else echo new; fi"
}
hashes() {  # Pruefsummen, die auf allen Rechnern einer Kohorte gleich sein muessen: Run-Ordner $2, Job-Log $3
    on "$1" "cd $MODEL_DIR/runs/$2 && md5sum config.json dataset_splits.csv \$(ls pathways.json families.json 2>/dev/null) | cut -c1-12 | tr '\n' ' '
             grep -m1 -o 'sha256 [0-9a-f]*.*sha256 [0-9a-f]*' $3"
}

# ---------------------------------------------------------------- 1. Jobs starten
log "Start $MODEL${VARIANT:+ | Variante $VARIANT ($SET)} | Zeitstempel $STAMP | Rechner: $(for e in $PLAN; do echo "${e%%:*}"; done | sort -u | tr '\n' ' ')${EPOCHS:+| TEST mit $EPOCHS Epoche(n)}"
for e in $PLAN; do
    IFS=: read -r h c f <<<"$e"; job=$(jobname "$c" "$f")
    case $(state "$h" "$job") in
        running) log "$job@$h laeuft bereits, wird nicht neu gestartet" ;;
        0)       log "$job@$h bereits fertig, uebersprungen" ;;
        *)       if on "$h" "mkdir -p $STATE/status && rm -f $STATE/status/$job.rc && tmux new-session -d -s $SP-$job 'MODEL=$MODEL VARIANT=$VARIANT SET=$SET bash $ROOT/job.sh $c $f $STAMP $EPOCHS'"; then
                     log "START $job@$h ($c, Folds $f) | Log: $h:$STATE/logs/$job.log"
                 else
                     log "FEHLER: $job@$h konnte nicht gestartet werden"; exit 1
                 fi ;;
    esac
done

# ---------------------------------------------------------------- 2. Warten
declare -A RC=()
last=-300
while :; do
    pending=0
    for e in $PLAN; do
        IFS=: read -r h c f <<<"$e"; job=$(jobname "$c" "$f")
        [[ -n ${RC[$job]:-} ]] && continue
        s=$(state "$h" "$job")
        case $s in
            running|"") pending=$((pending + 1)) ;;   # "" = Rechner gerade nicht erreichbar -> spaeter erneut fragen
            0) RC[$job]=0
               log "FERTIG $job@$h | $(on "$h" "grep -h '^Fold .* gespeichert' $STATE/logs/$job.log" | sed 's/ gespeichert | C-Index (letzte Epoche):/ C-Index/' | tr '\n' ' ')" ;;
            *) RC[$job]=$s
               log "FEHLER $job@$h ($s) | Log: $h:$STATE/logs/$job.log"
               on "$h" "tail -n 15 $STATE/logs/$job.log" | sed 's/^/        /' | tee -a "$STATE/logs/progress.log" ;;
        esac
    done
    (( pending == 0 )) && break
    if (( SECONDS - last >= 300 )); then
        last=$SECONDS
        for e in $PLAN; do
            IFS=: read -r h c f <<<"$e"; job=$(jobname "$c" "$f")
            [[ -n ${RC[$job]:-} ]] && continue
            p=$(on "$h" "grep -ho '^\[Fold [0-9]\] Epoch [0-9]*/[0-9]*' $STATE/logs/$job.log 2>/dev/null" |
                awk '{last[$2] = $0} END {for (k in last) print last[k]}' | sort | tr '\n' ' ')
            log "  laeuft $job@$h: ${p:-Vorbereitung (Daten laden, Splits, KMeans)}"
        done
    fi
    sleep 30
done
failed=$(for j in "${!RC[@]}"; do [[ ${RC[$j]} == 0 ]] || echo "$j"; done | tr '\n' ' ')
if [[ -n $failed ]]; then
    log "ABBRUCH, fehlgeschlagen: $failed. Nach der Behebung denselben Befehl erneut starten (fertige Jobs werden uebersprungen)."
    exit 1
fi
log "Alle Trainings-Jobs fertig. Pruefen und Sammeln auf $HERE"

# ---------------------------------------------------------------- 3. + 4. Pruefen, sammeln, zusammenfuehren
for c in $COHORTS; do
    tag=${c#TCGA-}; run=""; ref=""
    for e in $PLAN; do
        IFS=: read -r h cc f <<<"$e"; [[ $cc == "$c" ]] || continue
        job=$(jobname "$c" "$f")
        name=$(on "$h" "cd $MODEL_DIR/runs && ls -d ${c}_*_$STAMP")
        [[ -n $name && $name != *$'\n'* ]] || { log "FEHLER: $c@$h kein eindeutiger Run-Ordner: $name"; exit 1; }
        run=${run:-$name}
        [[ $name == "$run" ]] || { log "FEHLER: $c Run-Ordner $name@$h statt $run"; exit 1; }
        sums=$(hashes "$h" "$run" "$STATE/logs/$job.log")
        ref=${ref:-$sums}
        [[ $sums == "$ref" ]] || { log "FEHLER: $c@$h weicht ab: '$sums' statt '$ref'"; exit 1; }
        if [[ $h != "$HERE" ]]; then
            mkdir -p "$STATE/logs/$h"
            rsync -a "$h:$MODEL_DIR/runs/$run" "$MODEL_DIR/runs/" &&
                rsync -a "$h:$ROOT/fold_results/$run" "$ROOT/fold_results/" &&
                rsync -a "$h:$STATE/logs/$job.log" "$STATE/logs/$h/" || { log "FEHLER beim Kopieren von $h ($c)"; exit 1; }
        fi
    done
    log "$c: alle Rechner identisch (md5 config/splits/pathways|families + sha256 Notebooks: $ref)"
    for k in 0 1 2 3 4; do
        for p in "$MODEL_DIR/runs/$run/fold_$k.log" "$MODEL_DIR/runs/$run/checkpoints/last_model_fold_$k.pt" \
                 "$ROOT/fold_results/$run/fold_$k.pkl"; do
            [[ -s $p ]] || { log "FEHLER: $p fehlt"; exit 1; }
        done
    done
    if [[ -e $STATE/status/merge_$tag.done ]]; then log "$c bereits zusammengefuehrt, uebersprungen"; continue; fi
    # Lock: parallel laufende Varianten schreiben sonst gleichzeitig runs/experiment_summary.csv
    (flock 9 && cd "$MODEL_DIR" && PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg \
        "$PY" -u "$ROOT/cluster_job.py" merge --notebook "$MODEL.ipynb" --cohort "$c" --stamp "$STAMP" \
        ${EPOCHS:+--epochs "$EPOCHS"} ${SET:+--set "$SET"}) 9>"$ROOT/merge.lock" > "$STATE/logs/merge_$tag.log" 2>&1
    rc=$?
    after=$(cd "$MODEL_DIR/runs/$run" && md5sum config.json dataset_splits.csv $(ls pathways.json families.json 2>/dev/null) | cut -c1-12 | tr '\n' ' '
            grep -m1 -o 'sha256 [0-9a-f]*.*sha256 [0-9a-f]*' "$STATE/logs/merge_$tag.log")
    if [[ $rc -ne 0 || $after != "$ref" ]]; then
        log "FEHLER: Merge $c (Exit-Code $rc, Pruefsummen '$after' statt '$ref') | Log: $STATE/logs/merge_$tag.log"
        exit 1
    fi
    touch "$STATE/status/merge_$tag.done"
    log "OK    $(grep -F '5-Fold CV' "$STATE/logs/merge_$tag.log") | $run"
done
log "FERTIG | Runs: $HERE:$MODEL_DIR/runs/ (mit experiment_summary.csv)"
