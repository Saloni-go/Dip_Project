### II.17 Combining features: a classifier experiment (beyond the original scope)

Scope note. The proposal and Sections II.1-II.12 deliberately measured properties without training a classifier. This section goes beyond that scope to answer the question left open in II.11 - do individually weak features become useful when combined? It is an addition, not part of the original plan, and should be read (and, if necessary, cleared with the instructor) as such.

Data and models. The existing main-study crop features are used unchanged (no new extraction): the four branch tables joined on sample_id give 6,848 crops and 1,120 features after removing identifier/bookkeeping columns, the 224-crop positive control and 14 constant features. Two models: L2 logistic regression (median imputation and standardisation fitted in each training fold; penalty chosen by grouped inner CV over [0.001, 0.01, 0.1]) and gradient boosting (histogram GBM with fixed, pre-specified settings, to allow interactions). Both use balanced class weights. Models are trained on crops.

Leak-free evaluation. A fake a_b carries the face of b, so folds are grouped by the official split pair {a, b} (25 groups), never by frame or by video; every split was audited for group, video, target and face-identity overlap (all zero). 5-fold grouped CV was repeated with 5 seeds (values below: mean +- SD over seeds). The best single feature is chosen inside each training fold - unlike the 0.71 of II.11, which was selected on all data. A label-permutation null (video labels permuted within split pairs, the full procedure rerun) shows chance level empirically. Per-method tasks compare a method's fakes with the originals of the same targets; 'any fake' uses all originals against all fakes. Video AUC = AUC of the mean crop score per video; paired AUC = share of matched pairs in which the fake scores higher than its own original (needs the original, so an upper bound on a reference-free detector).

![Evaluation protocol of the combination experiment: features of the four branches, folds grouped by official split pair, every fitted step (imputation, scaling, penalty, best single feature) inside the training folds, held-out scores at three units, model reliance, and a label-permutation null that reruns the whole procedure.](figures/combination_cv/design.png)

Held-out discrimination (own task):

| Task | Best single, frame | Best single, video | Best family alone (LR, video) | All four LR, frame | All four LR, video | All four GBM, video | Null LR video: mean / 95% (p) |
|---|---|---|---|---|---|---|---|
| Deepfakes | 0.58 +- 0.01 | 0.58 +- 0.01 | spatial 0.78 | 0.77 +- 0.01 | 0.79 +- 0.02 | 0.72 +- 0.01 | 0.51 / 0.59 (p = 0.020) |
| Face2Face | 0.68 +- 0.03 | 0.70 +- 0.03 | colour 0.77 | 0.77 +- 0.01 | 0.78 +- 0.02 | 0.82 +- 0.01 | 0.50 / 0.58 (p = 0.020) |
| FaceSwap | 0.64 +- 0.02 | 0.66 +- 0.02 | colour 0.70 | 0.74 +- 0.01 | 0.77 +- 0.01 | 0.80 +- 0.02 | 0.50 / 0.61 (p = 0.020) |
| NeuralTextures | 0.64 +- 0.02 | 0.65 +- 0.02 | colour 0.91 | 0.88 +- 0.02 | 0.90 +- 0.02 | 0.97 +- 0.02 | 0.49 / 0.58 (p = 0.020) |
| Any fake (all four) | 0.60 +- 0.00 | 0.61 +- 0.01 | colour 0.79 | 0.76 +- 0.01 | 0.76 +- 0.02 | 0.77 +- 0.01 | 0.51 / 0.57 (p = 0.020) |

![Video-level held-out AUC per feature set and model (mean +- SD over seeds); the shaded region is below the 95th percentile of the label-permutation null.](figures/combination_cv/auc_overview_video_auc.png)

![Label-permutation null (video labels permuted within split pairs, full procedure rerun) against the observed video AUC of the four-family models, per task.](figures/combination_cv/null_video_auc.png)

Paired AUC (fake vs its own original):

| Task | Best single, frames | All four LR, frames | All four LR, videos | All four GBM, frames |
|---|---|---|---|---|
| Deepfakes | 0.68 +- 0.04 | 0.95 +- 0.00 | 0.96 +- 0.01 | 0.82 +- 0.01 |
| Face2Face | 0.78 +- 0.02 | 1.00 +- 0.00 | 1.00 +- 0.00 | 0.98 +- 0.01 |
| FaceSwap | 0.70 +- 0.02 | 0.96 +- 0.01 | 0.98 +- 0.02 | 0.87 +- 0.01 |
| NeuralTextures | 0.80 +- 0.05 | 1.00 +- 0.00 | 1.00 +- 0.00 | 1.00 +- 0.00 |
| Any fake (all four) | 0.73 +- 0.00 | 0.94 +- 0.01 | 0.95 +- 0.01 | 0.87 +- 0.01 |

![Four-family LR at three units of evaluation: one crop (frame), the mean of a video's crops (video), and against the fake's own original (paired frames / videos); bars = SD over seeds.](figures/combination_cv/auc_kinds_lr.png)

Leave-one-family-out: video AUC lost when a family is removed from the four-family model (LR / GBM; > 0 = the family adds information the others do not carry):

| Task | wavelet | spatial | colour | resampling |
|---|---|---|---|---|
| Deepfakes | -0.004 / +0.012 | +0.070 / +0.038 | +0.013 / +0.016 | -0.002 / +0.000 |
| Face2Face | +0.010 / -0.005 | -0.042 / +0.040 | +0.056 / +0.061 | +0.008 / +0.002 |
| FaceSwap | +0.020 / +0.014 | +0.032 / +0.020 | +0.074 / +0.094 | +0.019 / +0.002 |
| NeuralTextures | -0.014 / -0.006 | -0.002 / +0.028 | +0.073 / +0.012 | +0.011 / -0.003 |
| Any fake (all four) | -0.020 / +0.008 | +0.025 / +0.033 | +0.055 / +0.026 | -0.001 / -0.003 |

![Leave-one-family-out contribution per task and model.](figures/combination_cv/lofo_video_auc.png)

Cross-method transfer (all four families, LR, video AUC on unseen split pairs; diagonal = own method):

| Model | test Deepfakes | test Face2Face | test FaceSwap | test NeuralTextures |
|---|---|---|---|---|
| trained on Deepfakes | 0.79 | 0.70 | 0.55 | 0.72 |
| trained on Face2Face | 0.63 | 0.78 | 0.67 | 0.61 |
| trained on FaceSwap | 0.58 | 0.70 | 0.77 | 0.46 |
| trained on NeuralTextures | 0.59 | 0.56 | 0.48 | 0.90 |
| trained on Any fake (all four) | 0.73 | 0.77 | 0.71 | 0.83 |

![Cross-method transfer matrix (LR).](figures/combination_cv/transfer_lr.png)

Best single feature chosen inside the training folds (training-fold AUC is optimistic, held-out is not):

| Task | Most often chosen | Share of folds | Distinct features chosen | Training-fold AUC (max) | Held-out frame AUC |
|---|---|---|---|---|---|
| Deepfakes | wav_B_LH_p01 (wavelet) | 32% | 6 | 0.62 | 0.58 |
| Face2Face | col_chroma_Cr_hp_kurtosis (colour) | 96% | 2 | 0.72 | 0.68 |
| FaceSwap | col_chroma_Cr_hp_kurtosis (colour) | 96% | 2 | 0.68 | 0.64 |
| NeuralTextures | sp_Y_gradmag0_p01 (spatial) | 60% | 4 | 0.72 | 0.64 |
| Any fake (all four) | wav_B_LH_p01 (wavelet) | 96% | 2 | 0.61 | 0.60 |

What the models rely on, next to the statistics of II.3 (supported features per family and method):

| Method | Family | Supported features (II.3) | LOFO drop (LR) | Permutation importance (LR) | Permutation importance (GBM) | Share of abs. LR coefficients |
|---|---|---|---|---|---|---|
| Deepfakes | wavelet | 128 | -0.004 | +0.068 | +0.025 | 19% |
| Deepfakes | spatial | 71 | +0.070 | +0.101 | +0.057 | 43% |
| Deepfakes | colour | 112 | +0.013 | +0.042 | +0.023 | 36% |
| Deepfakes | resampling | 10 | -0.002 | +0.004 | -0.000 | 1% |
| Face2Face | wavelet | 154 | +0.010 | -0.005 | +0.021 | 20% |
| Face2Face | spatial | 362 | -0.042 | +0.011 | +0.055 | 36% |
| Face2Face | colour | 172 | +0.056 | +0.109 | +0.060 | 43% |
| Face2Face | resampling | 14 | +0.008 | +0.017 | +0.004 | 1% |
| FaceSwap | wavelet | 55 | +0.020 | +0.079 | +0.058 | 22% |
| FaceSwap | spatial | 1 | +0.032 | +0.075 | +0.013 | 40% |
| FaceSwap | colour | 66 | +0.074 | +0.123 | +0.090 | 37% |
| FaceSwap | resampling | 14 | +0.019 | +0.021 | +0.003 | 1% |
| NeuralTextures | wavelet | 177 | -0.014 | -0.015 | -0.003 | 15% |
| NeuralTextures | spatial | 221 | -0.002 | +0.018 | +0.035 | 33% |
| NeuralTextures | colour | 201 | +0.073 | +0.166 | +0.113 | 49% |
| NeuralTextures | resampling | 13 | +0.011 | +0.019 | -0.002 | 3% |

Feature level: Spearman correlation of the mean |standardised LR coefficient| with the report's |d_av| and |unpaired AUC - 0.5|, and how many of the 20 largest coefficients are 'supported' features:

| Method | rho(abs. coef., abs. d_av) | rho(abs. coef., abs. AUC deviation) | Top-20 supported | All supported |
|---|---|---|---|---|
| Deepfakes | 0.13 | 0.18 | 70% | 29% |
| Face2Face | 0.18 | 0.16 | 100% | 63% |
| FaceSwap | 0.17 | 0.21 | 60% | 12% |
| NeuralTextures | 0.11 | 0.11 | 90% | 55% |

Largest standardised LR coefficients (mean over folds and seeds; sign = direction for 'fake'):

| Task | Top 5 features |
|---|---|
| Deepfakes | sp_Y_lapresp0_p25 (+0.97); sp_Y_lapresp0_iqr (-0.96); sp_Y_lpyr0_p50 (+0.94); sp_Y_lapresp0_p75 (-0.93); sp_Y_gauss5_skew (+0.84) |
| Face2Face | sp_Y_lpyr0_p50 (+0.81); sp_Y_lapresp0_p75 (-0.79); sp_Y_lapresp0_p50 (-0.74); sp_Y_lapresp0_iqr (-0.73); col_chroma_Cr_hp_hist_entropy (+0.71) |
| FaceSwap | col_chroma_Cr_hp_hist_entropy (+0.74); col_chroma_Cr_hp_log_energy (+0.61); col_chroma_Cr_hp_abs_mean (+0.51); col_chroma_Cb_hp_hist_entropy (+0.46); sp_Y_gauss2_max_abs (+0.46) |
| NeuralTextures | sp_Y_gradmag0_p01 (+0.80); col_chroma_Cr_hp_abs_mean (+0.51); col_chroma_Cb_hp_abs_mean (+0.45); sp_Y_lapresp0_p50 (-0.45); col_chroma_Cb_hp_p_abs95 (-0.45) |
| Any fake (all four) | col_rgb_B_hp_hist_entropy (-1.34); col_chroma_Cr_hp_hist_entropy (+1.08); sp_Y_lapresp0_p25 (+1.04); sp_Y_lapresp0_iqr (-1.03); sp_Y_lapresp0_p75 (-1.01) |

![Grouped permutation importance of each family (held-out crops).](figures/combination_cv/importance_family.png)

Summary of the numbers:

- Deepfakes: best single feature 0.58, four families LR 0.79 / GBM 0.72 (video AUC); null 95th percentile 0.59.
- Face2Face: best single feature 0.70, four families LR 0.78 / GBM 0.82 (video AUC); null 95th percentile 0.58.
- FaceSwap: best single feature 0.66, four families LR 0.77 / GBM 0.80 (video AUC); null 95th percentile 0.61.
- NeuralTextures: best single feature 0.65, four families LR 0.90 / GBM 0.97 (video AUC); null 95th percentile 0.58.
- Any fake (all four): best single feature 0.61, four families LR 0.76 / GBM 0.77 (video AUC); null 95th percentile 0.57.

<!-- DISCUSSION: written after inspecting the run (see reports/part2_combination_cv_discussion.md) -->

**What the combination experiment shows.**

- Individually weak features become informative together. The best single feature, chosen inside the training folds, reaches a video AUC of 0.58-0.70. The four-family model reaches 0.76-0.90 (LR) and 0.72-0.97 (GBM). The 95th percentile of the label-permutation null is 0.57-0.61, and every task is above all permutations. This answers the question left open in II.11. The in-fold choice also shows how optimistic a feature chosen on all data is: training-fold AUC was 0.61-0.72, held-out AUC 0.58-0.68, and both are below the 0.71 of II.11.
- One family carries most of the information that no other family replaces: the chrominance high-pass residuals (colour). They have the largest leave-one-family-out drop for Face2Face, FaceSwap, NeuralTextures and any fake (+0.055 to +0.074, LR) and, for the three methods, the largest permutation importance (+0.109 to +0.166). Deepfakes is the exception, where the finest-scale Laplacian response (spatial) dominates: drop +0.070, importance +0.101.
- Wavelet features have many supported differences (55-177 per method) but are redundant given the other families: their leave-one-family-out drop is -0.020 to +0.020. Both the Haar detail bands and the finest Laplacian level respond to the same fine-scale detail.
- Resampling features account for 1-3% of the absolute LR coefficients and add almost nothing, even for NeuralTextures. That is the one method the detector flags, but its signal is already covered by the other families.
- The models do not simply reweight the strongest single features. Coefficient size and single-feature effect size rank-correlate only weakly (rho 0.11-0.21), yet 60-100% of the 20 largest coefficients belong to supported features. The largest coefficients often come in pairs with opposite signs on the same filter response (for Deepfakes: lower quartile +0.97 and interquartile range -0.96 of the finest Laplacian response). So the models read a change in the shape of the distribution, not a single shift.
- Gradient boosting is better than LR for Face2Face, FaceSwap and NeuralTextures (video AUC 0.82 / 0.80 / 0.97 against 0.78 / 0.77 / 0.90), which points to interactions between features. It is worse for Deepfakes (0.72 against 0.79). With 25 groups and fixed settings, this difference should not be over-read.
- Given the fake's own original, the model ranks the fake higher in 94-100% of pairs. Against unrelated real videos, the video AUC is 0.76-0.90. The gap is the natural variation between videos. This is the multivariate form of the single-feature finding of II.11: the traces are consistent within a pair, small compared with how much videos differ.
- The traces are method-specific. Cross-method transfer gives 0.46-0.72, and FaceSwap and NeuralTextures models are at or below chance on each other's fakes (0.46, 0.48). A model trained on all four methods together comes within 0.01-0.07 of each method's own model (0.71-0.83). Different traces can coexist in one linear model, which agrees with the absence of a common single-frame artifact in II.5.

Caveats: 25 split pairs give intervals of about +-0.05 on these AUCs, and the permutation p-value cannot fall below 1/(permutations + 1). The models measure joint information in this subset, not the performance of a deployable detector.
