# Result tables

The numbers behind the report (`reports/`), copied from the ADA cluster on 2 December 2026. Only small text
tables are here (CSV / JSON / Markdown, each < 5 MB, 37 MB in total). The full outputs - per-crop feature tables
(`features.parquet`), accumulated maps, predictions - are in Google Drive (`DIP/Dip_Project outputs (2026-12-02)`,
private; see the main README, section "Data and results"). Face crops and video frames are not shared anywhere: they are derived from
FaceForensics++ / DeepFakeDetection, whose terms of use do not allow redistribution; they are regenerated exactly
by the pipeline (`scripts/preprocess_faces.py`).

Every directory mirrors `outputs/<study>/` of the pipeline, so paths in the code and the report apply unchanged.

| Directory | Study | Config | Report |
|---|---|---|---|
| `main50/` | FF++, 50 targets, c0 | `configs/main50.yaml` | Part II |
| `main50/*_grid16/` | resampling with the H.264 macroblock fix | `configs/main50_grid16.yaml` | II.14 |
| `main50/*temporal*` | temporal analysis (clips of 8 frames) | `configs/temporal50.yaml`, `temporal_pilot.yaml` | II.16 |
| `compression50/` | FF++, 50 targets, c0 / c23 / c40 | `configs/compression50.yaml` | II.6-II.7, II.13 |
| `compression50/*_grid16/` | resampling fix at every level | `configs/compression50_grid16.yaml` | II.14 |
| `compression50/*temporal_comp50` | temporal analysis at every level | `configs/temporal_compression50.yaml` | II.16 |
| `dfd50/` | DeepFakeDetection (Google/Jigsaw), 49 pairs, c23 / c40 | `configs/dfd50.yaml` | II.19 |
| `dfd50/cross_dataset/` | FF++ <-> DFD: replication of effects, model transfer | `scripts/cross_dataset.py` | II.19 |
| `dfd50/*temporal*` | temporal analysis on DFD (c23 / c40) and its FF++ comparison | `configs/dfd_temporal.yaml` | II.19 |
| `pair_recovery/` | common-width and time-offset audit of the excluded pairs | `scripts/audit_pair_recovery.py` | II.22 |

Main files per directory:

- `<branch>/comparison/*.csv` (wavelet, spatial, resampling, colour): per-branch real-vs-fake comparisons.
- `evaluation*/runs/<run>/effects.csv`: one row per feature x method x level - effect sizes (d_av, d_z, CIs),
  sign-flip p-values, BH / BY / Holm q-values, `supported`. `shortlist.csv`, `feature_summary.csv`,
  `run_summary.json`; `experiments/` holds the cross-method, compression and decoding experiments.
- `combination*/metrics.csv`, `headline.csv`, `null_summary.csv`, `importance.csv`, `family_share.csv`:
  cross-fitted models (Section II.13).
- `temporal*/summary.json`, `clips.csv`: clip sampling and status of the temporal analysis.
- `dfd50/cross_dataset/replication*.csv`, `transfer.csv`, `within.csv`: Section II.19.

Excluded here (on Drive): `features.parquet`, `predictions.parquet`, per-repeat metrics, frame manifests, video
metadata, inventory and the face-crop QA tables.
