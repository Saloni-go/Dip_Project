### II.18 Compression analysis with the repeated-CV combination framework (extends II.6 and II.13)

Section II.6 measured, feature by feature, how much of each real-vs-fake difference survives H.264 compression; Section II.13 combined the families within and across levels with a first evaluation framework. Here the stricter framework of Section II.17 (same models, folds and settings) is rerun on the compression study, to ask (1) how well the combined models do at each level separately, (2) whether a model trained at one level works at another, and (3) which families keep their predictive contribution as compression gets heavier, and whether that matches the statistical signal retention of II.6. Like II.13 and II.17, this goes beyond the project's original no-classifier scope; the models measure joint information, they are not proposed detectors.

Data. The existing compression-study features (no new extraction): 20,544 crops (c0 6,848, c23 6,848, c40 6,848; identical crops at every level, 0 crops missing at some level and dropped), 1,120 features (wavelet 243, spatial 479, colour 381, resampling 17) after the II.17 exclusions and 14 features constant over all levels. One feature set for all levels, so a model fitted at one level can score another. Resampling features: resampling.

Evaluation. 5-fold CV grouped by official split pair (25 groups), repeated with 5 seeds (the same fold assignment as II.17 for the same seed). A held-out split pair is held out at every level at once, so a model never sees any copy (c0, c23 or c40) of a test identity; the leakage audit between the training crops and the test crops of all levels was zero for every split. For each training level (c0, c23, c40, mixed; mixed = all levels pooled) every model is fitted once per fold and scores the held-out crops at every level: test level = training level gives the within-level result, any other test level the cross-compression transfer. Models: L2 logistic regression (LR, penalty by grouped inner CV over [0.001, 0.01, 0.1]) and gradient boosting (GBM, fixed settings), on each family alone, all four, and all four minus one family; best single feature chosen inside the training folds. Values: mean over seeds (+- SD); 95% intervals [in brackets] from 1000 cluster-bootstrap resamples of split pairs on the seed-averaged scores; label-permutation null (20 permutations per training level and task, video labels permuted within split pairs at the training level, full procedure rerun; the null models also score the other levels, which gives a null for transfer).

**1. Within each level.** Held-out frame AUC (own task), training and test crops at the same level:

| Task | Level | Best single | Best family alone (LR) | All four LR [95% CI] | All four GBM | All four LR, video AUC | Null 95th pct. (p) |
|---|---|---|---|---|---|---|---|
| Deepfakes | c0 | 0.58 | spatial 0.76 | 0.77 +- 0.01 [0.74, 0.83] | 0.70 | 0.79 | 0.61 (p = 0.048) |
|  | c23 | 0.59 | spatial 0.68 | 0.71 +- 0.02 [0.68, 0.78] | 0.68 | 0.73 | 0.61 (p = 0.048) |
|  | c40 | 0.57 | spatial 0.67 | 0.71 +- 0.02 [0.69, 0.79] | 0.67 | 0.75 | 0.62 (p = 0.048) |
| Face2Face | c0 | 0.68 | colour 0.74 | 0.77 +- 0.01 [0.72, 0.85] | 0.79 | 0.78 | 0.55 (p = 0.048) |
|  | c23 | 0.56 | spatial 0.59 | 0.61 +- 0.02 [0.59, 0.66] | 0.62 | 0.61 | 0.53 (p = 0.048) |
|  | c40 | 0.53 | spatial 0.59 | 0.57 +- 0.01 [0.55, 0.61] | 0.57 | 0.58 | 0.54 (p = 0.048) |
| FaceSwap | c0 | 0.64 | colour 0.68 | 0.74 +- 0.01 [0.70, 0.81] | 0.77 | 0.77 | 0.58 (p = 0.048) |
|  | c23 | 0.59 | spatial 0.61 | 0.65 +- 0.01 [0.63, 0.71] | 0.64 | 0.67 | 0.58 (p = 0.048) |
|  | c40 | 0.56 | spatial 0.61 | 0.59 +- 0.01 [0.57, 0.63] | 0.59 | 0.60 | 0.59 (p = 0.190) |
| NeuralTextures | c0 | 0.64 | colour 0.90 | 0.88 +- 0.02 [0.86, 0.94] | 0.95 | 0.90 | 0.55 (p = 0.048) |
|  | c23 | 0.62 | colour 0.67 | 0.66 +- 0.01 [0.64, 0.72] | 0.70 | 0.67 | 0.55 (p = 0.048) |
|  | c40 | 0.59 | spatial 0.61 | 0.62 +- 0.01 [0.60, 0.67] | 0.61 | 0.64 | 0.57 (p = 0.048) |
| Real vs any fake | c0 | 0.60 | colour 0.76 | 0.76 +- 0.01 [0.74, 0.81] | 0.74 | 0.76 | 0.54 (p = 0.048) |
|  | c23 | 0.61 | spatial 0.61 | 0.62 +- 0.01 [0.60, 0.67] | 0.62 | 0.63 | 0.53 (p = 0.048) |
|  | c40 | 0.60 | spatial 0.60 | 0.60 +- 0.02 [0.57, 0.65] | 0.59 | 0.61 | 0.56 (p = 0.048) |

Gain of combining (all four LR minus best single feature, frame AUC, 95% cluster-bootstrap interval):

| Task | c0 | c23 | c40 |
|---|---|---|---|
| Deepfakes | +0.19 [+0.13, +0.24] | +0.12 [+0.07, +0.18] | +0.14 [+0.10, +0.19] |
| Face2Face | +0.11 [+0.04, +0.18] | +0.04 [-0.00, +0.09] | +0.03 [-0.00, +0.08] |
| FaceSwap | +0.10 [+0.04, +0.17] | +0.07 [+0.03, +0.11] | +0.03 [-0.00, +0.08] |
| NeuralTextures | +0.21 [+0.12, +0.28] | +0.02 [-0.03, +0.08] | +0.03 [-0.00, +0.06] |
| Real vs any fake | +0.16 [+0.13, +0.21] | +0.02 [-0.02, +0.06] | +0.01 [-0.03, +0.06] |

![Within-level held-out frame AUC against compression level: each family alone (thin), best single feature (dashed), all four families (LR blue, GBM black); bars = SD over seeds; shaded = below the 95th percentile of the permutation null.](figures/compression50/compression_cv/auc_by_level_frame_auc.png)

**2. Across levels.** Frame AUC of the four-family LR trained at one level and tested on the held-out split pairs at another (in brackets: the model trained at the test level itself; * = above all transfer-null values, p <= 0.05):

| Task | c0 -> c23 | c0 -> c40 | c23 -> c0 | c40 -> c0 | c23 -> c40 | c40 -> c23 |
|---|---|---|---|---|---|---|
| Deepfakes | 0.68* (within 0.71) | 0.66* (within 0.71) | 0.71* (within 0.77) | 0.64* (within 0.77) | 0.70* (within 0.71) | 0.68* (within 0.71) |
| Face2Face | 0.61* (within 0.61) | 0.55* (within 0.57) | 0.65* (within 0.77) | 0.56 (within 0.77) | 0.56* (within 0.57) | 0.56 (within 0.61) |
| FaceSwap | 0.61* (within 0.65) | 0.56* (within 0.59) | 0.64* (within 0.74) | 0.56* (within 0.74) | 0.56* (within 0.59) | 0.57* (within 0.65) |
| NeuralTextures | 0.65* (within 0.66) | 0.57* (within 0.62) | 0.74* (within 0.88) | 0.59 (within 0.88) | 0.60* (within 0.62) | 0.61* (within 0.66) |
| Real vs any fake | 0.60* (within 0.62) | 0.58* (within 0.60) | 0.64* (within 0.76) | 0.51 (within 0.76) | 0.57* (within 0.60) | 0.55* (within 0.62) |

Training on all three levels pooled (mixed) versus training at the test level (LR frame AUC, mixed / within; last column GBM mixed at c0 / c40):

| Task | test c0 | test c23 | test c40 | GBM mixed c0 / c40 |
|---|---|---|---|---|
| Deepfakes | 0.75 / 0.77 | 0.72 / 0.71 | 0.70 / 0.71 | 0.68 / 0.67 |
| Face2Face | 0.68 / 0.77 | 0.61 / 0.61 | 0.57 / 0.57 | 0.73 / 0.56 |
| FaceSwap | 0.67 / 0.74 | 0.62 / 0.65 | 0.58 / 0.59 | 0.65 / 0.58 |
| NeuralTextures | 0.82 / 0.88 | 0.67 / 0.66 | 0.61 / 0.62 | 0.83 / 0.61 |
| Real vs any fake | 0.72 / 0.76 | 0.62 / 0.62 | 0.60 / 0.60 | 0.68 / 0.59 |

Loss from applying a model at a level it was not trained on: within-level AUC minus transfer AUC at the test level (LR, frame AUC, 95% cluster-bootstrap interval; > 0 = the level's own model is better):

| Task | c0 model at c40 | c0 model at c23 | c40 model at c0 | mixed at c0 | mixed at c40 |
|---|---|---|---|---|---|
| Deepfakes | +0.07 [+0.03, +0.11] | +0.03 [+0.00, +0.07] | +0.13 [+0.08, +0.18] | +0.02 [-0.02, +0.05] | +0.02 [-0.01, +0.05] |
| Face2Face | +0.01 [-0.01, +0.05] | +0.00 [-0.03, +0.04] | +0.21 [+0.15, +0.28] | +0.09 [+0.05, +0.13] | -0.00 [-0.02, +0.02] |
| FaceSwap | +0.03 [-0.01, +0.07] | +0.05 [+0.02, +0.08] | +0.18 [+0.12, +0.24] | +0.07 [+0.02, +0.11] | +0.00 [-0.02, +0.03] |
| NeuralTextures | +0.05 [+0.02, +0.09] | +0.01 [-0.01, +0.04] | +0.31 [+0.25, +0.37] | +0.06 [+0.01, +0.12] | +0.01 [-0.01, +0.03] |
| Real vs any fake | +0.03 [-0.01, +0.08] | +0.02 [-0.01, +0.05] | +0.26 [+0.22, +0.31] | +0.04 [+0.01, +0.07] | +0.00 [-0.03, +0.04] |

![Cross-compression transfer of the four-family LR: rows = training level (mixed = all levels), columns = test level (held-out split pairs); bold = within level.](figures/compression50/compression_cv/transfer_lr_frame_auc.png)

![The same for gradient boosting.](figures/compression50/compression_cv/transfer_gbm_frame_auc.png)

**3. Which families keep their contribution.** Per family and level (c0 / c23 / c40): frame AUC of the family alone (LR), leave-one-family-out drop (all four minus all but the family, LR; > 0 = information no other family carries) and grouped permutation importance (frame AUC lost when the family's columns are permuted jointly in held-out crops, LR and GBM):

| Task | Family | Alone (LR) | LOFO drop (LR) | Perm. importance (LR) | Perm. importance (GBM) |
|---|---|---|---|---|---|
| Deepfakes | wavelet | 0.66 / 0.63 / 0.64 | +0.006 / +0.030 / +0.011 | +0.100 / +0.102 / +0.084 | +0.062 / +0.079 / +0.044 |
|  | spatial | 0.76 / 0.68 / 0.67 | +0.066 / +0.068 / +0.064 | +0.140 / +0.113 / +0.128 | +0.097 / +0.081 / +0.094 |
|  | colour | 0.68 / 0.60 / 0.61 | +0.011 / +0.013 / +0.039 | +0.107 / +0.082 / +0.110 | +0.043 / +0.019 / +0.024 |
|  | resampling | 0.53 / 0.49 / 0.50 | -0.003 / +0.005 / +0.002 | +0.005 / -0.000 / -0.000 | -0.000 / -0.000 / -0.000 |
| Face2Face | wavelet | 0.63 / 0.58 / 0.55 | +0.009 / +0.003 / -0.005 | +0.025 / +0.043 / +0.029 | +0.054 / +0.042 / +0.021 |
|  | spatial | 0.69 / 0.59 / 0.59 | -0.025 / +0.009 / +0.013 | +0.107 / +0.085 / +0.061 | +0.101 / +0.070 / +0.042 |
|  | colour | 0.74 / 0.55 / 0.54 | +0.056 / +0.004 / -0.013 | +0.176 / +0.045 / +0.030 | +0.152 / +0.022 / +0.018 |
|  | resampling | 0.54 / 0.52 / 0.50 | +0.008 / +0.007 / -0.002 | +0.020 / +0.010 / +0.001 | +0.005 / +0.002 / -0.000 |
| FaceSwap | wavelet | 0.65 / 0.61 / 0.58 | +0.014 / +0.016 / -0.002 | +0.114 / +0.085 / +0.038 | +0.102 / +0.053 / +0.024 |
|  | spatial | 0.64 / 0.61 / 0.61 | +0.024 / +0.017 / +0.019 | +0.103 / +0.075 / +0.059 | +0.051 / +0.070 / +0.081 |
|  | colour | 0.68 / 0.61 / 0.53 | +0.062 / +0.017 / -0.019 | +0.148 / +0.067 / +0.022 | +0.130 / +0.026 / +0.017 |
|  | resampling | 0.55 / 0.52 / 0.51 | +0.011 / +0.000 / -0.001 | +0.019 / +0.003 / -0.002 | +0.002 / +0.000 / -0.000 |
| NeuralTextures | wavelet | 0.65 / 0.59 / 0.59 | -0.014 / -0.010 / +0.007 | -0.000 / +0.010 / +0.032 | -0.002 / +0.026 / +0.028 |
|  | spatial | 0.78 / 0.63 / 0.61 | -0.005 / +0.001 / +0.006 | +0.062 / +0.041 / +0.047 | +0.085 / +0.024 / +0.068 |
|  | colour | 0.90 / 0.67 / 0.59 | +0.071 / +0.034 / -0.007 | +0.268 / +0.143 / +0.122 | +0.251 / +0.129 / +0.026 |
|  | resampling | 0.68 / 0.52 / 0.50 | +0.010 / -0.005 / +0.002 | +0.034 / +0.001 / +0.001 | +0.020 / +0.000 / +0.000 |
| Real vs any fake | wavelet | 0.63 / 0.60 / 0.58 | -0.008 / +0.010 / +0.006 | +0.097 / +0.063 / +0.037 | +0.044 / +0.043 / +0.040 |
|  | spatial | 0.69 / 0.61 / 0.60 | +0.022 / +0.025 / +0.011 | +0.130 / +0.058 / +0.047 | +0.080 / +0.042 / +0.041 |
|  | colour | 0.76 / 0.57 / 0.57 | +0.054 / +0.001 / +0.009 | +0.143 / +0.036 / +0.056 | +0.105 / +0.019 / +0.012 |
|  | resampling | 0.53 / 0.48 / 0.51 | -0.001 / -0.002 / -0.006 | +0.000 / -0.001 / -0.002 | -0.001 / -0.000 / +0.000 |

![Predictive contribution of each family within each level: family alone (AUC - 0.5), leave-one-family-out drop and permutation importance (LR).](figures/compression50/compression_cv/contribution_by_level.png)

Statistical versus predictive retention, relative to c0. Statistical (II.6): c0-supported differences that are retained at the level (stable or changed values, same sign, effect >= half) and the ratio of median |d_av| of supported features; predictive (this section): (AUC_level - 0.5) / (AUC_c0 - 0.5) of the family alone, and the same ratio for its LOFO drop and permutation importance (only where the c0 value is above a small floor). Agreement uses 0.5 for both:

| Level | Method | Family | Retained / supported at c0 (II.6) | abs. d_av ratio | Predictive retention (alone) | (LOFO) | (perm.) | Agreement |
|---|---|---|---|---|---|---|---|---|
| c23 | Deepfakes | wavelet | 113 / 128 (88%) | 1.03 | 81% | - | 102% | both kept |
|  |  | spatial | 61 / 71 (86%) | 0.95 | 71% | 104% | 81% | both kept |
|  |  | colour | 91 / 112 (81%) | 0.89 | 56% | 121% | 76% | both kept |
|  |  | resampling | 0 / 10 (0%) | - | -19% | - | - | both lost |
|  | Face2Face | wavelet | 119 / 154 (77%) | 0.79 | 57% | - | 172% | both kept |
|  |  | spatial | 353 / 362 (98%) | 0.95 | 49% | - | 79% | statistics only |
|  |  | colour | 96 / 172 (56%) | 0.82 | 19% | 7% | 25% | statistics only |
|  |  | resampling | 1 / 14 (7%) | 0.43 | 41% | - | 52% | both lost |
|  | FaceSwap | wavelet | 7 / 55 (13%) | 1.32 | 72% | 111% | 74% | predictive only |
|  |  | spatial | 1 / 1 (100%) | 0.70 | 84% | 72% | 73% | both kept |
|  |  | colour | 0 / 66 (0%) | - | 58% | 27% | 45% | predictive only |
|  |  | resampling | 0 / 14 (0%) | 0.43 | 49% | 1% | 16% | both lost |
|  | NeuralTextures | wavelet | 151 / 177 (85%) | 1.06 | 61% | - | - | both kept |
|  |  | spatial | 207 / 221 (94%) | 0.92 | 47% | - | 67% | statistics only |
|  |  | colour | 149 / 201 (74%) | 0.46 | 43% | 48% | 53% | statistics only |
|  |  | resampling | 0 / 13 (0%) | - | 9% | -46% | 2% | both lost |
| c40 | Deepfakes | wavelet | 78 / 128 (61%) | 0.96 | 84% | - | 84% | both kept |
|  |  | spatial | 44 / 71 (62%) | 0.77 | 65% | 97% | 92% | both kept |
|  |  | colour | 69 / 112 (62%) | 0.74 | 58% | 354% | 103% | both kept |
|  |  | resampling | 0 / 10 (0%) | - | -0% | - | - | both lost |
|  | Face2Face | wavelet | 61 / 154 (40%) | 0.88 | 36% | - | 116% | both lost |
|  |  | spatial | 302 / 362 (83%) | 0.89 | 48% | - | 57% | statistics only |
|  |  | colour | 76 / 172 (44%) | 1.07 | 15% | -23% | 17% | both lost |
|  |  | resampling | 1 / 14 (7%) | 0.27 | 10% | - | 6% | both lost |
|  | FaceSwap | wavelet | 0 / 55 (0%) | - | 53% | -12% | 34% | predictive only |
|  |  | spatial | 0 / 1 (0%) | - | 78% | 77% | 57% | predictive only |
|  |  | colour | 0 / 66 (0%) | - | 19% | -31% | 15% | both lost |
|  |  | resampling | 0 / 14 (0%) | - | 21% | -11% | -8% | both lost |
|  | NeuralTextures | wavelet | 110 / 177 (62%) | 0.70 | 58% | - | - | both kept |
|  |  | spatial | 162 / 221 (73%) | 0.79 | 40% | - | 76% | statistics only |
|  |  | colour | 109 / 201 (54%) | 0.52 | 22% | -10% | 46% | statistics only |
|  |  | resampling | 0 / 13 (0%) | - | 2% | 16% | 2% | both lost |

Agreement counts (method x family cells): c23: both kept 6, both lost 4, predictive only 2, statistics only 4, undefined (no c0 signal) 4; c40: both kept 4, both lost 7, predictive only 2, statistics only 3, undefined (no c0 signal) 4.

Spearman correlations over method x family cells (retention: across the two notions of retention at a level; cross-section: statistics at a level against the family's predictive value at the same level; 16 cells, descriptive):

| Kind | Level | Statistic | Predictive | Cells | rho | p |
|---|---|---|---|---|---|---|
| retention | c23 | stat_retention | pred_retention_alone | 16 | +0.55 | 0.028 |
| retention | c23 | stat_retention | pred_retention_lofo_lr | 9 | +0.66 | 0.053 |
| retention | c23 | stat_retention | pred_retention_lofo_gbm | 10 | +0.24 | 0.511 |
| retention | c23 | stat_retention | pred_retention_perm_lr | 14 | +0.69 | 0.007 |
| retention | c23 | stat_retention | pred_retention_perm_gbm | 12 | +0.69 | 0.014 |
| retention | c40 | stat_retention | pred_retention_alone | 16 | +0.46 | 0.074 |
| retention | c40 | stat_retention | pred_retention_lofo_lr | 9 | +0.53 | 0.143 |
| retention | c40 | stat_retention | pred_retention_lofo_gbm | 10 | +0.20 | 0.575 |
| retention | c40 | stat_retention | pred_retention_perm_lr | 14 | +0.61 | 0.020 |
| retention | c40 | stat_retention | pred_retention_perm_gbm | 12 | +0.41 | 0.182 |
| cross section | c0 | n_supported | alone_lr | 16 | +0.65 | 0.007 |
| cross section | c0 | median_abs_dav_supported | alone_lr | 16 | -0.14 | 0.602 |
| cross section | c0 | max_abs_auc_dev | alone_lr | 16 | +0.70 | 0.003 |
| cross section | c0 | n_supported | lofo_lr | 16 | -0.23 | 0.402 |
| cross section | c0 | n_supported | perm_lr | 16 | +0.28 | 0.286 |
| cross section | c23 | n_supported | alone_lr | 16 | +0.41 | 0.117 |
| cross section | c23 | median_abs_dav_supported | alone_lr | 13 | +0.39 | 0.188 |
| cross section | c23 | max_abs_auc_dev | alone_lr | 16 | +0.85 | 0.000 |
| cross section | c23 | n_supported | lofo_lr | 16 | -0.03 | 0.922 |
| cross section | c23 | n_supported | perm_lr | 16 | +0.43 | 0.094 |
| cross section | c40 | n_supported | alone_lr | 16 | +0.50 | 0.051 |
| cross section | c40 | median_abs_dav_supported | alone_lr | 10 | +0.16 | 0.651 |
| cross section | c40 | max_abs_auc_dev | alone_lr | 16 | +0.82 | 0.000 |
| cross section | c40 | n_supported | lofo_lr | 16 | +0.09 | 0.734 |
| cross section | c40 | n_supported | perm_lr | 16 | +0.51 | 0.041 |

![Statistical retention (share of c0-supported differences retained, II.6) against predictive retention of the family alone, per method (marker) and family (colour).](figures/compression50/compression_cv/retention_scatter.png)

Summary of the numbers:

- Deepfakes: four families LR 0.77 / 0.71 / 0.71 vs best single 0.58 / 0.59 / 0.57 (c0 / c23 / c40); c0 model at c40 0.66, c40 model at c0 0.64, mixed at c0 / c40 0.75 / 0.70.
- Face2Face: four families LR 0.77 / 0.61 / 0.57 vs best single 0.68 / 0.56 / 0.53 (c0 / c23 / c40); c0 model at c40 0.55, c40 model at c0 0.56, mixed at c0 / c40 0.68 / 0.57.
- FaceSwap: four families LR 0.74 / 0.65 / 0.59 vs best single 0.64 / 0.59 / 0.56 (c0 / c23 / c40); c0 model at c40 0.56, c40 model at c0 0.56, mixed at c0 / c40 0.67 / 0.58.
- NeuralTextures: four families LR 0.88 / 0.66 / 0.62 vs best single 0.64 / 0.62 / 0.59 (c0 / c23 / c40); c0 model at c40 0.57, c40 model at c0 0.59, mixed at c0 / c40 0.82 / 0.61.
- Real vs any fake: four families LR 0.76 / 0.62 / 0.60 vs best single 0.60 / 0.61 / 0.60 (c0 / c23 / c40); c0 model at c40 0.58, c40 model at c0 0.51, mixed at c0 / c40 0.72 / 0.60.

<!-- DISCUSSION: written after inspecting the run (see reports/part2_compression_cv_discussion.md) -->

