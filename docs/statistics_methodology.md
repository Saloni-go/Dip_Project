# Statistical methodology

## 1. How the branch outputs are consumed

| Branch | Input file | Feature columns |
|---|---|---|
| Haar wavelet | `<outputs.dir>/wavelet/features.parquet` | `wav_*` |
| Laplacian / gradients | `<outputs.dir>/spatial/features.parquet` | `sp_*` |
| Resampling (Li et al.) | `<outputs.dir>/resampling/features.parquet` | `rs_native_*` (the 224-crop positive control `rs_control_*` and bookkeeping columns are excluded) |
| Colour | `<outputs.dir>/colour/features.parquet` | `col_*` |

Every branch table has one row per face crop with the same id columns (written by the face
preprocessing): `sample_id`, `match_key`, `target_id`, `source_id`, `role`, `method`, `compression`,
`frame_index`, `split`. Timestamps come from `faces/faces.parquet`.

`integrate` writes `evaluation/features_long/<family>.parquet` - one row per (crop, feature) with
`family, feature, value` and the identities `video_id` (`<compression>/<category>/<target>[_<source>]`),
`pair_video` (`<compression>/<target>`: an original video and every fake made from it), `match_key`
(`<compression>/<target>/<frame>`), `target_id`, `source_id`, `method`, `frame_index`, `timestamp_s`,
`compression`. Nothing is averaged at this stage; real/fake association is kept through `match_key`
and `pair_video`. `feature_catalog.csv` lists every feature with its parsed metadata.

## 2. Sampling structure

* ~32 frames are sampled per video; frames of one video are strongly correlated (same person, scene,
  camera, compression). They are **not independent observations**.
* Each manipulated video is derived from one original video (`target_id`) and matched frame by frame
  (same index, same crop window). Real and fake values are therefore **paired**.
* The independent units are **video pairs**: n = number of target videos (10 in the pilot).

Consequently, the primary analysis works on video-level paired differences
`D_t = mean_j (x_fake(t, j) - x_real(t, j))`, one per target video t, separately for every
(feature, method, compression).

## 3. Tests and effect sizes (`evaluation/inference.py`)

| Quantity | Level | Role |
|---|---|---|
| exact sign-flip permutation test of mean(D_t) = 0 | video | **primary p-value** (`p_signflip_video`); exact for n <= 16 |
| Wilcoxon signed-rank on D_t, paired t on D_t | video | secondary |
| random-intercept model d_tj = b0 + u_t + e_tj (optional) | frame, clustered | secondary; Wald p anti-conservative with few videos |
| Wilcoxon on frame differences ignoring videos | frame | **naive reference only** (shows pseudo-replication) |
| d_av = mean D / sqrt((sd_real_v^2 + sd_fake_v^2)/2) | video | primary magnitude |
| d_z, Hedges g_z | video | paired standardized difference |
| cluster-bootstrap 95% CI (resample videos) | video | uncertainty of mean D, d_av, paired AUC |
| Wasserstein-1 (raw and / sd_real) | frame and video | distribution distance |
| overlap coefficient OVL, AUC, paired AUC, Cliff's delta | frame | separability / overlap (descriptive) |
| ICC of frame differences, design effect, effective n | frame | how much clustering inflates naive tests |

Why sign flips: under H0 (no real/fake difference) the labels inside each matched video pair are
exchangeable, so every sign pattern of D_t is equally likely. The test needs no normality and no
equal variances and is exact for small n.

## 4. Multiple testing (`evaluation/multiple.py`)

Thousands of tests are run (features x methods x compressions). Reported for every test:
the raw primary p-value and
* `q_bh_primary` - Benjamini-Hochberg FDR within each family (feature family x method x compression)
* `q_by_primary` - Benjamini-Yekutieli (valid under arbitrary dependence; features are correlated)
* `q_holm_primary` - Holm family-wise error rate
* the same three over all tests (`*_global`).
Labels use `q_bh_primary`; BY and global versions show how robust a finding is to stricter control.

## 5. Heterogeneity and compression (`evaluation/heterogeneity.py`)

* Across methods: Friedman test of D_t over the four methods (blocks = target videos), range of d_av,
  sign agreement.
* Across compression levels (when c23/c40 are analysed): d_av per level, attenuation |d_av(c)| / |d_av(c0)|,
  sign flips, and a Wilcoxon test of the change in D_t for the same target videos.

## 6. Interpretation support (`evaluation/interpret.py`)

Per (feature, method, compression): `magnitude` (|d_av| < 0.2 / 0.5 / 0.8), `supported`
(BH q < 0.05 **and** bootstrap CI excludes 0 **and** >= 5 videos), `overlap` (substantial if OVL >= 0.8
or paired AUC in [0.4, 0.6]), and `evidence_class` strong / moderate / weak / negligible. Per feature:
`method_specific`, `consistent_across`; per feature and method: `compression_affected`. A shortlist of
the largest effects per family is grouped into redundancy groups (Spearman |rho| >= 0.9 on real frames)
so that near-duplicate features are not counted as independent evidence.

These outputs map onto the questions of the project: strong differences (`evidence_class = strong`),
weak differences (`weak`), technique dependence (`method_specific`, Friedman p), compression
dependence (`compression_affected`), substantial overlap (`overlap = substantial`).

## 7. Limitations

* **Few independent units.** With n video pairs the smallest attainable sign-flip p-value is 2/2^n
  (n = 10: 0.002). With hundreds of features per family, BH can only declare features significant
  when many share small p-values; absence of significance in the pilot is not evidence of no effect.
* **Effect sizes from ~10 videos are imprecise** - always read them with their bootstrap CIs. Cluster
  bootstrap CIs are themselves unreliable below ~10 clusters (too narrow).
* **Statistical significance is not practical usefulness.** A supported difference with OVL near 1 or
  paired AUC near 0.5 does not separate individual frames. Nothing here is a classifier evaluation:
  no train/test split, no threshold selection, no accuracy claim.
* **Correlated features.** Many features measure related quantities (e.g. energy at adjacent scales).
  BH assumes positive dependence; BY is reported as the conservative alternative; redundancy groups
  avoid double counting.
* **Effects depend on the analysis choices** (crop window from the original frame, 1.3x enlargement,
  224 resize for three branches, luminance channel choices) and on the FF++ generation pipeline; they
  describe this dataset, not deepfakes in general.
* **Frame sampling.** 32 uniformly spaced frames per video; within-video temporal dependence is
  handled by aggregation, not modelled.
* **Thresholds** for magnitude classes are conventional anchors, not calibrated for this data.

## 8. Reproducibility

Each run writes `evaluation/runs/<run_name>/` with `config.json` (full configuration),
`provenance.json` (git commit and dirty flag, package versions, SHA-256 of every input feature table,
SLURM job id, host), all statistical outputs as CSV and Parquet, `run_summary.json`, and `logs.txt`
(pointers to the timestamped logs in `logs/`). Inference is seeded and cached per
(family, method, compression); figures are regenerated from the saved tables with
`statistical_analysis.py plot` (no recomputation).
