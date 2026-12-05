# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Training and evaluation code for the survival-prediction benchmark. Project overview: `../../CLAUDE.md`. Data documentation: `../Datensatz/data-transfer-student/README.md`.

## Layout

- `models_training_notebooks/<MODEL>/` — one folder per model: ABMIL, TRANSMIL (WSI-only); SNN, MLP and variants `*_20k` (full ~20k-gene RNA) / `*_mcat` (MCAT genomic signatures) (omics-only); MCAT, MOTCAT, SURVPATH, healnet, mcat_bidirectional (multimodal). Each is a self-contained notebook or `train_<COHORT>.py`. There is no shared library: data loading, cohort building and CV code are copied into each model and must stay identical across models.
- `training_10ep/` — batch re-training driver (see below). `generated/` holds auto-generated scripts, so don't edit them.
- `evaluation/eval.ipynb` — collects run results into comparison tables.
- `own_models_architecture/` — development notebook for the own model.
- `figures/`, `Paper/figures/` — Python scripts that generate paper figures.

## Shared experimental protocol (must stay identical across all models so results are comparable)

- `build_wsi_cohort()`: drop missing or ≤0 survival, keep slides that have CONCH v1.5 `.h5` features (and omics if required), **one slide per patient** (lowest `DX` number, then most patches). Omics-only models use it too, so all models see the same patients and folds.
- 5-fold `StratifiedGroupKFold`, grouped by TCGA tissue source `site` (protects against batch effects), stratified by event.
- Discrete-time survival: time bins are fit per fold on **uncensored training** patients only; NLL survival loss; the metric is the censored C-index (`sksurv`).
- Each model has a `config` dict literal. Runs are written to `<model>/runs/<COHORT>_<timestamp>/` with `config.json` and `summary.json`.
- Key IDs: `case_id` = first 12 chars of the barcode, `sample` = first 15, `slide_id` = WSI file stem.

## Running

Training runs on a remote GPU server. Paths like `/loctmp/mue37538/...` are hardcoded in `BASE_DIR` and `train_all.sh`. On the server the model folders live under `self_paced_research/models/`; locally they are under `models_training_notebooks/`. Each model family has its own conda env (`survpath`, `mil`, `healnet`, `mcat`, `transmil`, `motcat`; mapping in `train_all.sh`).

```bash
# All models x all cohorts, 10 epochs, resumable (skips logs/<MODEL>_<COHORT>.done)
cd training_10ep
tmux new -d -s training "bash train_all.sh"; tail -f logs/progress.log

# Single model / cohort (with the matching env's python)
python run_one.py <MODEL_FOLDER> <TCGA-COHORT> <EPOCHS> [--check]
```

`run_one.py` extracts the code cells from the model's notebook (or `train_<COHORT>.py`), patches only `"cohort"` and `"epochs"` in the config, and refuses to run unless the rest of the config matches the latest 20-epoch reference run. At the end, `train_all.sh` re-executes `evaluation/eval.ipynb` via `nbconvert`.

Figures: `bash figures/render_figure.sh` (needs chromium and inkscape).
