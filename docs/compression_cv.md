# Compression analysis with the repeated-CV combination framework (report Section II.18)

Extends Section II.6 (per-feature statistics at c0 / c23 / c40) and Section II.13 (combination within and across
levels) by running the evaluation framework of Section II.17 (`combination_cv/`, "A") on the compression study.
Nothing in `combination_cv/`, `combination/` or the study outputs is modified; everything is new and writes to a
new directory.

**Inputs.** Existing per-crop features of the compression study, all levels in one table:
`outputs/compression50/{wavelet,spatial,colour,resampling}/features.parquet` (50 targets, identical crops at c0,
c23, c40: 6,848 per level). Optional, for item 3: the II.6 statistics
`outputs/compression50/evaluation/runs/compression/effects.parquet` and
`.../experiments/compression/stability_classes.csv`. For item 4: `resampling_grid16/` and `evaluation_grid16/`
(Section II.14).

| Item | What | Where |
|---|---|---|
| 1 | A's models (LR, GBM, in-fold best single feature; each family, all four, all-but-one) trained and tested at each level separately | `within_level.csv`, `bootstrap.csv`, `null_summary.csv` |
| 2 | Cross-compression transfer: every fit scores the held-out split pairs at every level (c0 -> c23/c40, c40 -> c0, ...); "mixed" = trained on all levels pooled | `transfer.csv`, `bootstrap.csv` (within - transfer contrasts) |
| 3 | Which families keep their predictive contribution (family alone, leave-one-family-out, grouped permutation importance per level) next to II.6's signal retention (share of c0-supported differences retained) | `contribution_by_level.csv`, `retention_comparison.csv`, `retention_correlation.csv` |
| 4 | Same analysis with the H.264-grid-fixed resampling features (II.14) | run `v1_grid16` (`configs/compression_cv_grid16.yaml`) |
| 5 | Report section II.18, every number generated from the tables | `reports/build_compression_cv_section.py` -> `reports/part2_compression_cv.md` |

**Design (what is the same as A, what is added).**

| | |
|---|---|
| Same as II.17 | features and exclusions, split-pair groups, `fold_assignment` (same seed -> same folds), models and settings, 5 seeds, LOFO, grouped permutation importance, video-level permutation null; the c0 numbers are directly comparable with II.17 / II.13. |
| Folds across levels | a held-out split pair is held out at **all** levels at once; the leakage audit compares the training crops with the test crops of every level (a c23 copy of a training identity is never "unseen"). |
| One feature set | features dropped only if constant over all levels, so a model trained at one level can score another. Crops present at only some levels are dropped (audited; 0 expected). |
| Transfer from the same fit | training level L, test level L' != L: no refitting, no extra tuning on the test level. |
| Mixed training | all levels pooled; only `mixed_fsets` (best single, all four) to keep the run time down. |
| Transfer null | the null models (labels permuted at the training level) also score the other levels with the true labels, which gives a chance reference for transfer AUCs. |
| Cluster bootstrap | seed-averaged scores, 1,000 resamples of split pairs; AUCs and paired contrasts (all four - single best, within - transfer, mixed - within) share each resample. |
| Retention comparison | per method x family x level: statistical retention = retained / supported at c0 (stable_retained + retained_unstable, II.6); predictive retention = (AUC_L - 0.5) / (AUC_c0 - 0.5) of the family alone, and the same ratio for LOFO and permutation importance (only where the c0 value exceeds a floor); agreement label at 0.5; Spearman over the 16 cells. |

**Run (ADA, same venv as combination_cv).**
```bash
sbatch scripts/slurm/compression_cv.sbatch
```
```bash
CONFIG=configs/compression_cv_grid16.yaml sbatch scripts/slurm/compression_cv.sbatch
```
Then, with the results synced back:
```bash
python reports/build_compression_cv_section.py --run outputs/compression50/compression_cv/runs/v1 --figures visualizations/compression50/compression_cv/v1 --grid16-run outputs/compression50/compression_cv/runs/v1_grid16
```
The interpretive paragraph goes in `reports/part2_compression_cv_discussion.md` (appended by the builder if present).
The section is written to `reports/part2_compression_cv.md`; `reports/assemble_final.py` is not changed, so inserting
it into the final report is a separate step.

**Cost.** Roughly three times the II.17 main CV (one per training level) plus the mixed fits, plus the null
(3 levels x 5 tasks x 20 permutations x 5 folds, LR). `--no-null` or fewer `seeds` for a quick first look.

Tests: `tests/test_compression_cv.py` (synthetic tables at three levels with a fragile colour trace and a robust
spatial trace: assembly, identical crops, leakage audit, transfer, bootstrap, null, retention comparison, figures,
report builder, config inheritance).
