# Dense Passage Retrieval Implementation

This repository contains a local Dense Passage Retrieval (DPR) implementation and NBA-domain experiment/report artifacts.

The project adapts the official DPR codebase to NBA article data and documents how passages, questions, dense embeddings, retrieval, and evaluation outputs were produced.

## What This Project Contains

- A local copy of the DPR implementation code under `DPR-main/`
- NBA preprocessing scripts for baseline and output-only relational datasets
- Experiment/report generation scripts under `workspace/`
- Final HTML report and visualization assets under `reports/`
- Lightweight result summaries under `results/`

Large generated artifacts are intentionally excluded from this repository.

## Main Files

- `DPR-main/`
  - DPR source code, configuration files, and training/retrieval entry points.

- `preprocessing/nba_preprocess_baseline.py`
  - Builds the baseline NBA DPR training/evaluation format.

- `preprocessing/nba_preprocess_output_only_relational.py`
  - Builds the output-only relational DPR dataset format.

- `workspace/run_nba_report_experiments_v004.py`
  - Runs the NBA DPR experiment workflow used for the report.

- `workspace/generate_report_v005_template_aligned.py`
  - Generates the report layout aligned with the paper-style explanation.

- `reports/dpr_nba_implementation_report_v016.html`
  - Final HTML report.

- `reports/assets/`
  - Visualization assets used by the report.

- `results/`
  - Lightweight metrics and preprocessing summaries.

## Not Included

The following are intentionally not uploaded:

- Python virtual environments
- raw NBA data files
- full generated DPR training datasets
- dense embedding files
- FAISS indexes
- model checkpoints such as `dpr_biencoder.*`
- training/retrieval logs
- local Hydra outputs
- paper PDF and extracted paper snippets

## Reproduction Notes

To rerun the experiment, prepare the NBA dataset locally and regenerate the DPR-format data using the preprocessing scripts. Then use the DPR training, embedding, and retrieval scripts under `DPR-main/` with the NBA-specific config files under `DPR-main/conf/`.

The uploaded report is based on local experiment artifacts generated in May 2026.
