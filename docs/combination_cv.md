# Feature combination study, repeated-CV variant (report Section II.17; independent of the II.13 pipeline in `combination/`)

**Question.** Do individually weak features (best single unpaired AUC about 0.7, report II.11) become useful
when combined? This goes beyond the project's original no-classifier scope (check with the instructor).

**Inputs.** The existing per-crop features `outputs/main50/{wavelet,spatial,colour,resampling}/features.parquet`
(c0, 6,848 crops). No new extraction. Optional: `outputs/main50/evaluation/runs/main/effects.csv` (report statistics)
for the agreement check.

| Step | Where | What |
|---|---|---|
| Assembly | `combination_cv/data.py` | join on `sample_id` (1:1, losses reported); drop identifier/bookkeeping columns (`rs_*_N_v`, `tv_iterations`, `status`, `d_star_*`, ...), the 224-crop positive control `rs_control_*`, and constant features (label-free). No imputation or scaling here. |
| Groups | `data.attach_groups` | connected components of target-source links + official split pairs = split pair {a, b} (25 groups). `a_b` carries b's face, so grouping by target alone would leak identities (tested in `tests/test_combination_cv.py`). |
| CV | `combination_cv/evaluate.py` | 5 grouped folds, repeated over seeds 0-4 (`default_rng(seed)`); same assignment for every task / feature set / model of a seed; every split audited for group, video, target and identity overlap (abort on any). |
| Models | `combination_cv/models.py` | LR: training-fold median imputation + standardisation + L2 LR, C by grouped inner CV (3 folds) over {0.001, 0.01, 0.1}; GBM: `HistGradientBoostingClassifier`, fixed pre-specified settings (200 iterations, lr 0.05, 15 leaves, min 40 per leaf, L2 1.0); both `class_weight="balanced"`. Single best feature: |AUC - 0.5| ranked on the training crops only. |
| Feature sets | `pipeline.feature_sets` | single best (in-fold), each family alone, all four, all four minus one family (leave-one-family-out). |
| Tasks | `data.task_mask` | real vs each method (originals of the same targets: matched, balanced) and real vs any fake. |
| Metrics | `evaluate.metrics_table` | frame AUC; video AUC (mean crop score per video); paired AUC (fake vs its own original, frames by `match_key` and videos by target); cross-method transfer (every model scores all held-out crops). Mean +- SD over seeds. |
| Null | `pipeline._null` | video labels permuted within split pairs, the full procedure rerun (50 permutations LR, 20 GBM); empirical p = (1 + #null >= observed) / (n + 1). |
| Interpretation | `pipeline` | LR standardised coefficients by feature and family; grouped permutation importance (whole family / sub-family permuted jointly on held-out crops); agreement with `effects.csv` (supported counts, |d_av|, unpaired AUC). |

**Run.**
```bash
# once, on ADA - plain venv, no conda (same pinned versions as environment.yml):
python3 -m venv ~/venvs/combcv && ~/venvs/combcv/bin/pip install -r requirements-combination_cv.txt   # once; no conda needed
mkdir -p logs && sbatch scripts/slurm/combination_cv.sbatch    # reads outputs/main50 (or FEATURES=/path/to/main50)
# then, with the results synced back:
python reports/build_combination_cv_section.py --run outputs/main50/combination_cv/runs/v1 --figures visualizations/main50/combination_cv/v1
python reports/assemble_final.py                          # inserts II.17 after II.12
```
Results: `outputs/main50/combination_cv/runs/v1/` (a new directory; the script refuses to overwrite it unless `--force`).
The interpretive paragraph of II.17 goes in `reports/part2_combination_cv_discussion.md` after the results have been read;
every number in the section is generated from the result tables.
