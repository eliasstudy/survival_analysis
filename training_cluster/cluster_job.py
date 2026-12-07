"""Verteiltes Training eines Trainingsnotebooks (Standard: mcat_bidirectional_pathways.ipynb, sonst --notebook): die 5 Folds
einer Kohorte laufen auf mehreren Workstations.

Fuehrt die Code-Zellen des Notebooks aus (wie training_10ep/run_one.py) und aendert dabei nur:
  1. "cohort" in der Config, optional weitere Eintraege per --set (z.B. --set fusion=late_gated,aux_loss_weight=0.3, fuer
     Varianten), fuer Tests optional auch "epochs",
  2. den Zeitstempel im Run-Namen: auf allen Rechnern derselbe (--stamp), damit alle Folds einer Kohorte im selben
     Run-Ordner landen,
  3. in der Trainingszelle die Fold-Schleife des Parallel-Aufrufs (`for fold in range(n_folds)`): nur die Folds dieses
     Rechners. Jeder Fold laeuft wie im Notebook ueber joblib/loky mit n_jobs aus der Config (gleiche Thread-Limits pro
     Worker, gleicher Fold-Seed seed + fold, kein Feature-Cache).

Aufruf im Modell-Ordner (models/<Modell>/) mit dem Python des mcat-Envs (--notebook und --set bei train und merge gleich):
  python cluster_job.py train --cohort TCGA-KIRC --folds 0,1 --stamp 20261205_120000
      Zellen vor der Trainingszelle (Kohorte, Folds, Logger -> config.json, dataset_splits.csv, pathways.json bzw. families.json), dann die
      Trainingszelle bis einschliesslich `results = sorted(...)`. Jeder Fold schreibt wie im Notebook fold_<k>.log und
      checkpoints/last_model_fold_<k>.pt in den Run-Ordner. Das Ergebnis von run_fold geht zusaetzlich nach
      <ROOT>/fold_results/<Run-Name>/fold_<k>.pkl.
  python cluster_job.py merge --cohort TCGA-KIRC --stamp 20261205_120000
      Zellen vor der Trainingszelle, dann die 5 fold_<k>.pkl laden und den Rest der Trainingszelle ausfuehren
      (metrics_per_epoch.csv, oof_predictions.csv, summary.json, runs/experiment_summary.csv), also Code aus dem Notebook.
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import sys
from datetime import datetime
from pathlib import Path

NOTEBOOK = Path("mcat_bidirectional_pathways.ipynb")   # per --notebook ueberschreibbar
RESULTS_ROOT = Path(__file__).resolve().parent / "fold_results"
N_FOLDS = 5
SPLIT = 'results = sorted(results, key=lambda r: r["fold"])'  # Ende des Trainings, Beginn der Auswertung
FOLD_LOOP = re.compile(r"^(\s*)for fold in range\(n_folds\)\s*$", re.M)  # nur die Zeile im Parallel-Aufruf


class FixedClock:
    """Ersetzt datetime fuer den ExperimentLogger: now() liefert den gemeinsamen Zeitstempel aller Rechner."""

    def __init__(self, stamp: str):
        self._t = datetime.strptime(stamp, "%Y%m%d_%H%M%S")

    def now(self):
        return self._t


def patch_cells(cells: list, key: str, value: str) -> list:
    """Wie patch() in training_10ep/run_one.py: genau einen Config-Eintrag ersetzen."""
    pattern = re.compile(rf'^(\s*"{key}":\s*)("[^"]*"|-?\d+(?:\.\d*)?(?:e-?\d+)?|None|True|False)', re.M)
    out, total = [], 0
    for src in cells:
        src, n = pattern.subn(rf"\g<1>{value}", src)
        out.append(src)
        total += n
    if total != 1:
        sys.exit(f"FEHLER: '{key}' {total}x in der Config gefunden (erwartet: 1x)")
    return out


def parse_set(spec: str) -> list:
    """'a=1,b=late_gated' -> [("a", "1"), ("b", '"late_gated"')]: Werte als Python-Literal (Zahl, True/False/None, sonst String)."""
    out = []
    for item in filter(None, (spec or "").split(",")):
        key, sep, raw = item.partition("=")
        if not sep or not key:
            sys.exit(f"FEHLER: --set erwartet KEY=WERT, nicht {item!r}")
        if key in ("cohort", "epochs"):
            sys.exit(f"FEHLER: {key!r} nicht per --set setzen (dafuer gibt es --cohort/--epochs)")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = {"None": None, "True": True, "False": False}.get(raw, raw)
        out.append((key, json.dumps(value) if isinstance(value, str) else repr(value)))
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def prepare(cohort: str, stamp: str, epochs: int = None, overrides: list = ()):
    """Fuehrt alle Code-Zellen vor der Trainingszelle aus. Rueckgabe: (Namespace, Quelltext der Trainingszelle)."""
    nb = json.loads(NOTEBOOK.read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cells = patch_cells(cells, "cohort", json.dumps(cohort))
    for key, value in overrides:
        cells = patch_cells(cells, key, value)
    if epochs is not None:
        cells = patch_cells(cells, "epochs", str(epochs))
    idx = [i for i, src in enumerate(cells) if SPLIT in src]
    if len(idx) != 1 or cells[idx[0]].count(SPLIT) != 1:
        sys.exit("FEHLER: Trainingszelle nicht eindeutig gefunden")

    sys.path.insert(0, os.getcwd())  # wie im Notebook
    ns = {"__name__": "__main__"}
    for i, src in enumerate(cells[:idx[0]]):
        exec(compile(src, f"<{NOTEBOOK.name}: Code-Zelle {i}>", "exec"), ns)
        if "class ExperimentLogger" in src:
            ns["datetime"] = FixedClock(stamp)  # Run-Name <Kohorte>_<model_type>_<stamp> auf allen Rechnern gleich

    expected = f"{cohort}_{ns['config']['model_type']}_{stamp}"
    if ns["logger"].run_dir.name != expected:
        sys.exit(f"FEHLER: Run-Ordner {ns['logger'].run_dir.name}, erwartet {expected}")
    for key, value in overrides:   # pruefen, dass die Overrides wirklich in der Config angekommen sind
        if repr(ns["config"][key]) != repr(eval(value)):
            sys.exit(f"FEHLER: config[{key!r}] = {ns['config'][key]!r}, erwartet {value}")
    if overrides:
        print("Config-Overrides: " + ", ".join(f"{k}={ns['config'][k]!r}" for k, _ in overrides), flush=True)
    # Modellcode: eigenes Architektur-Notebook, bei MCAT.ipynb die Datei, aus der MCAT_Surv importiert wurde
    model_src = Path(ns["OWN_MODEL_NB"] if "OWN_MODEL_NB" in ns else sys.modules[ns["MCAT_Surv"].__module__].__file__)
    print(f"Notebook {NOTEBOOK.name} sha256 {sha256(NOTEBOOK)} | Modell {model_src.name} "
          f"sha256 {sha256(model_src)} | Run-Ordner {ns['logger'].run_dir}", flush=True)
    return ns, cells[idx[0]]


def train(args):
    folds = sorted({int(f) for f in args.folds.split(",")})
    if not folds or not set(folds) <= set(range(N_FOLDS)):
        sys.exit(f"FEHLER: ungueltige Folds {args.folds!r}")
    ns, cell = prepare(args.cohort, args.stamp, args.epochs, parse_set(args.set))

    head = cell[:cell.index(SPLIT) + len(SPLIT)]
    head, n = FOLD_LOOP.subn(rf"\g<1>for fold in {folds!r}", head)
    if n != 1:
        sys.exit(f"FEHLER: Fold-Schleife {n}x in der Trainingszelle gefunden (erwartet: 1x)")
    print(f"Folds auf diesem Rechner ({os.uname().nodename}): {folds}", flush=True)
    exec(compile(head, f"<{NOTEBOOK.name}: Trainingszelle, Folds {folds}>", "exec"), ns)

    results = ns["results"]
    if [r["fold"] for r in results] != folds:
        sys.exit(f"FEHLER: Ergebnisse fuer Folds {[r['fold'] for r in results]}, erwartet {folds}")
    out = RESULTS_ROOT / ns["logger"].run_dir.name
    out.mkdir(parents=True, exist_ok=True)
    for r in results:
        tmp = out / f"fold_{r['fold']}.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(r, f)
        tmp.rename(out / f"fold_{r['fold']}.pkl")
        print(f"Fold {r['fold']} gespeichert | C-Index (letzte Epoche): {r['c_index']:.4f}", flush=True)


def merge(args):
    ns, cell = prepare(args.cohort, args.stamp, args.epochs, parse_set(args.set))
    src = RESULTS_ROOT / ns["logger"].run_dir.name
    missing = [k for k in range(N_FOLDS) if not (src / f"fold_{k}.pkl").exists()]
    if missing:
        sys.exit(f"FEHLER: Ergebnisse fuer Folds {missing} fehlen in {src}")
    results = []
    for k in range(N_FOLDS):
        with open(src / f"fold_{k}.pkl", "rb") as f:
            results.append(pickle.load(f))
    ns["results"] = results
    tail = cell[cell.index(SPLIT):]
    exec(compile(tail, f"<{NOTEBOOK.name}: Trainingszelle, Auswertung>", "exec"), ns)


def main():
    global NOTEBOOK
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["train", "merge"])
    parser.add_argument("--cohort", required=True, choices=["TCGA-KIRP", "TCGA-KIRC", "TCGA-GBMLGG"])
    parser.add_argument("--folds", help="nur bei train, z.B. 0,4")
    parser.add_argument("--stamp", required=True, help="gemeinsamer Zeitstempel YYYYmmdd_HHMMSS")
    parser.add_argument("--epochs", type=int, default=None, help="nur fuer Tests, sonst gilt die Config")
    parser.add_argument("--notebook", default=str(NOTEBOOK), help="Trainingsnotebook im aktuellen Ordner")
    parser.add_argument("--set", default="", help="Config-Overrides KEY=WERT[,KEY=WERT], z.B. fusion=late_gated,aux_loss_weight=0.3")
    args = parser.parse_args()
    NOTEBOOK = Path(args.notebook)
    if not NOTEBOOK.exists():
        sys.exit(f"FEHLER: {NOTEBOOK} nicht im aktuellen Ordner {os.getcwd()}")
    if args.mode == "train":
        if not args.folds:
            sys.exit("FEHLER: train braucht --folds")
        train(args)
    else:
        merge(args)


if __name__ == "__main__":
    main()
