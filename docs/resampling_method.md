# Resampling branch: spectral correlation with a contrario false-alarm control

Reference: Y. Li, Q. Bammey, M. Gardella, T. Nikoukhah, R. Grompone von Gioi, M. Colom, J.-M. Morel,
*Image Resampling Detection via Spectral Correlation with False Alarm Control*, TechRxiv preprint,
19 March 2025, doi:10.36227/techrxiv.174235422.29936668/v1. Authors' reference code:
https://github.com/li-yanhao/ird (GPL-3.0; read for parameters, not copied).

## 1. Why the method works (paper Sec. II)

Resampling a signal of M samples to N samples by an interpolating filter phi gives (Theorem 1, Eq. 6)

    v~_n = M * sum_{z in Z} c_{zN+n}(phi) * u~_{zN+n}

so the output spectrum is an N-periodization of the M-periodic input spectrum, weighted by the
slowly varying Fourier coefficients of phi. Frequency components separated by kM (mod N) are built
from the same input components and become correlated (Theorem 3, Eq. 10-12); the correlation is
non-negligible only for |k| = 1. For one realisation, the correlation of two small *segments*
(patches) separated by kM is measurable (Eq. 13-14). In 2-D the same holds per axis: patches
separated by +-M1 (mod N1) rows (or +-M2 (mod N2) columns) are correlated. Natural images are not
white noise, and their content also correlates patches, hence a content-suppressing preprocessing.

## 2. Algorithm and paper-to-code map

| # | Step | Paper | Code |
|---|---|---|---|
| 0 | Greyscale | Sec. IV ("experiments ... on greyscale images") | `preprocess.luminance` (Y = 0.299R + 0.587G + 0.114B, reference `misc.py`) |
| 1a | Content suppression: rank transform, 7x7 | Sec. III-B Eq. 21, App. F | `preprocess.rank_transform` |
| 1b | Content suppression: TV residual (Chambolle, lambda = 1) | Sec. III-B, ref. [15], App. F | `preprocess.tv_residual` |
| 1c | Choice: rank for uncompressed, TV for JPEG | Sec. III-B, IV-A | `ResamplingDetector.preprocess_method` |
| 2 | 2-D DFT of the residual | Eq. 1 | `spectral.spectrum` |
| 3 | Non-overlapping patches P_i of size l1 x l2 | Sec. III-A | `spectral.patch_grid`, `correlations_all_distances` |
| 4 | Patch Q_i(d) shifted by d along the axis (mod N1) | Sec. III-A | `np.roll(spec, -d, axis=0)` in `correlations_all_distances` |
| 5 | Complex Pearson correlation, rho = abs(corr) | Eq. 15, Eq. S68 | `spectral.correlations_all_distances` |
| 6 | Local maximum test over [[d-r, d+r]], count k(d) | Eq. 16, Alg. 1 | `nfa.count_maxima_paper` |
| 7 | H0: k(d) ~ Bin(#P, 1/(2r+1)) | Eq. 19 | `nfa.nfa_paper` |
| 8 | NFA(d) = #C * B(k(d), #P, 1/(2r+1)), C = [[r+1, N1-r-1]] | Eq. 17-20 | `nfa.nfa_paper`, `nfa.binomial_tail` |
| 9 | JPEG distances kN1/8 excluded from C and from validation windows | Sec. III-C | `nfa.excluded_integer_distances`, `count_maxima_paper(excluded=...)` |
| 10 | Post-suppression of distances within +-3 of kN1/8 | Sec. III-C | `nfa.nfa_paper(post_suppress=3)` |
| 11 | Second axis by transposition | Sec. III-A ("the application to the other axis analogous") | `ResamplingDetector.detect` |
| 12 | Bidirectional cross validation, Eq. 23 | Sec. III-D | `crossval.cross_validate_paper` |
| 13 | Decision: resampled if some NFA(d) < epsilon | Sec. III-A | `features.summarize` (`detected_eps`) |
| 14 | Candidate original sizes {+-d + kN1} | Sec. III-A (last paragraph) | `detector.candidate_original_sizes` |
| 15 | Expected distances +-M mod N (and +-1, App. E) | Sec. III-A, App. E | `detector.expected_distances` |

### Formulas as implemented

Rank transform (Eq. 21): `R(x) = sum_{x' in 7x7(x)} 1{I(x') < I(x)}`.

TV residual ([15], option "fixed lambda"): `p <- (p + dt grad(div p - lambda f)) / (1 + dt |grad(div p - lambda f)|)`
until `max |p_new - p| < 1e-3`, `dt = 0.248`; `u = f - div p / lambda`; residual `f - u`.

Correlation (Eq. 15): `corr(x, y) = <x - m(x), y - m(y)> / (||x - m(x)|| ||y - m(y)||)`, `<x, y> = sum x_i conj(y_i)`.

Maxima count (Eq. 16): `k(d) = #{ i : rho(P_i, d) = max_{d' in [[d-r, d+r]]} rho(P_i, d') }`.

NFA (Eq. 20): `NFA(d) = (N1 - 2r - 1) * sum_{j=k(d)}^{#P} C(#P, j) (1/(2r+1))^j (1 - 1/(2r+1))^(#P-j)`.

Cross validation (Eq. 23): `NFA1_valid(d1) = max( NFA1(d1), min_{ |x/N2 - d1/N1| < beta } NFA2(x) )`.

## 3. Parameters

| Parameter | Value | Source |
|---|---|---|
| rank neighbourhood | 7 x 7 | paper App. F |
| TV lambda | 1 | paper App. F |
| TV dt, tolerance | 0.248, 1e-3 | ref. [15] IPOL code shipped with the reference implementation |
| patch size l | round(0.10 N) per axis | **not in the paper** - reference code `WINDOW_RATIO = 0.10` |
| r | 20 | **not in the paper** - reference code `NB_NEIGHBOR = 20` |
| beta | 0.005 | **not in the paper** - reference code `TOL_RATIO = 0.005` |
| JPEG block | 8, post-suppression +-3 | paper Sec. III-C |
| epsilon | 1 (a contrario default) | paper Sec. III-A |
| reference thresholds log10 NFA | rank -5, tv -7, none -17 | reference code `LOG_THRESHOLDS`; paper Tab. VIII gives the 1%-FPR values on 600x600 Raise-1k images (rank 1.4e-5, TV 2.2e-7 ... 1.8e-6) |

## 4. Ambiguities and differences between paper and reference code

`variant: paper` (default) follows the paper wherever it is explicit. `variant: official_code`
reproduces the reference implementation for cross-checking. Nothing is simplified in either.

| # | Point | Paper | Reference code | Implemented (paper variant) |
|---|---|---|---|---|
| A1 | Ordering of complex correlations | Eq. 15 gives a complex value; Eq. 16 takes a max without defining the order | modulus abs(corr) | modulus (only sourced choice) - both variants |
| A2 | Local maximum | "=" max of the window (ties count) | strictly greater than r neighbours on each side | ties count (paper) |
| A3 | Binomial tail | B(k,n,p) = P(X >= k) (Eq. 20) | `binom.sf(k)` = P(X > k) | P(X >= k) (paper) |
| A4 | Number of tests | #C = N1 - 2r - 1 | number of computed distances | #C = number of tested distances (paper) |
| A5 | JPEG distances | kN1/8, k = 1..7, removed from C and windows; then +-3 suppression | multiples of N1/16, removed per patch by nullifying 3 local-minimum-bounded segments | paper rule; for non-integer kN1/8 the integer distances within 0.5 are removed (paper silent) |
| A6 | Validation window with exclusions | "exclude ... from the intervals" | r nearest valid neighbours | r nearest valid neighbours, so p = 1/(2r+1) stays exact |
| A7 | Post-suppression scope | applied to distances already below epsilon | (not separate) | applied to all of them; identical decisions for every epsilon |
| A8 | Rank ties | strict "<" | ties add 0.5 | strict (paper); code variant uses 0.5 |
| A9 | Rank border | not specified | 3-pixel frame left at 0 | 0 frame (both variants; only sourced choice) |
| A10 | TV input | residual of the image | image truncated to uint8 before denoising | float image (no truncation) - minor deviation |
| A11 | TV stopping | [15]: until tolerance | no cap | tolerance + safety cap 5000 iterations (logged if reached) |
| A12 | Patch size, r, beta | not given | 0.10 N, 20, 0.005 | reference-code values |
| A13 | DFT normalisation | Eq. 1 (1/N) | orthonormal | orthonormal; correlations are scale invariant, no effect |

## 5. Application to FaceForensics++ (our extension, not part of the paper)

* **Native crops.** The detector runs on the square crop window cut from the decoded frame at its
  original resolution. The 224 x 224 crops used by the other branches are *resized*, i.e. resampled,
  so every real and fake crop would show resampling traces of the resize itself. Padded crops are skipped.
* **Positive control.** The same detector on the stored 224 crops must find d = +-crop_side mod 224
  (`lognfa_at_expected`, `d_star_is_expected`). This checks the implementation on face images.
* **Compression.** c0 (lossless H.264) is treated as uncompressed: rank transform, no JPEG handling.
  For c23/c40 the paper's JPEG-compressed setting (TV residual + suppression of kN/8 distances) is
  applied because H.264 also uses block transforms (4x4/8x8) with a deblocking filter. **The paper
  only studies JPEG**; this transfer is an assumption, configurable with `jpeg_suppression`.
* **What a detection means here.** FaceSwap/Deepfakes/NeuralTextures/Face2Face render a face and
  warp/blend it into the target frame; warping is a non-uniform resampling of part of the crop. The
  paper's detector is global (whole analysed image) and assumes uniform, aspect-preserving
  resampling, so it measures whether *the crop as a whole* carries a spectral-correlation trace.
  Results are reported both as decisions and as continuous measurements (min log10 NFA, maxima
  shares) because the paper's thresholds were calibrated on 600 x 600 natural images, not face crops.
* Crop sizes vary (about 150-400 px): N, #P and #C differ per crop; NFA already accounts for this.

## 6. Outputs

`<outputs.dir>/resampling/`: `shards/shard_XXXXX.parquet` (per crop, columns `rs_<source>_<stat>`,
see `resampling/features.py`), `shards/shard_XXXXX.npz` (log10 NFA curves `lognfa_<source>_<axis>`
with `_offsets`), `features.parquet`, `summary.json`, `comparison/` (`comparison_frame.csv`,
`comparison_video.csv`, `detection_rates.csv`, `mcnemar.csv`, `positive_control.csv`).

## 7. Faithfulness statement

All steps of the paper's detection method (Fig. 7) are implemented: content suppression (both
filters), DFT, non-overlapping spectral patches, complex Pearson correlation, local-maximum
counting, binomial NFA, JPEG-distance exclusion and suppression, and bidirectional cross validation.
Not implemented: nothing from the detection method. Parameters missing from the paper come from the
authors' code (Sec. 3). Every point where we had to choose is listed in Sec. 4. The code has not
yet been run against the authors' implementation; a numerical comparison on their example images
(`img/baboon.png`, `img/baboon_666.png`) is the planned check.

## 8. Decisions taken (2026-11-07)

1. **c23 / c40 (H.264).** Use the paper's JPEG setting: TV residual + exclusion/suppression of the
   kN/8 distances (`preprocess: auto`, `jpeg_suppression: auto`). Reason: H.264 uses 4x4/8x8 block
   transforms whose grid produces spectral peaks at multiples of N/8 (and N/4 = 2N/8, already
   included); without suppression these would be counted as resampling in every compressed crop.
   Recorded per crop (`rs_<source>_jpeg_handling`). Main analysis is on c0, where it is off.
2. **Thresholds.** Report three things: decisions at epsilon = 1 (the a contrario default, the only
   threshold that does not depend on calibration data), decisions at the reference code's
   thresholds (labelled as uncalibrated for face crops), and the continuous min log10 NFA. Real-vs-
   fake conclusions rest on the paired comparison of the continuous values and on McNemar tests.
3. **Cross-check with the reference implementation.** Done 2026-11-08 (results in section 5 and in the final report, Section II.12):
   `scripts/validate_resampling_vs_reference.py` runs the authors' code (separate env `ird-ref`,
   outside the repo) and ours on their example images. Acceptance: `official_code` variant within
   numerical tolerance of the reference; `paper` variant may differ only through the documented
   points A2-A8 and must detect the same distances on `baboon_666.png` (+-512 mod 666 = 154 / 512).

4. **FF++ c0 is not uncompressed (revised 2026-11-07 after the first pilot run).** With the
   uncompressed setting (rank transform, no JPEG handling) 96.6% of REAL native crops were called
   resampled, and for 99.1% of them the most significant distance satisfied d/N = k/8 (0.5, 0.25,
   0.75, 0.875; chance level about 16%). These are the 8x8 block-grid peaks the paper describes for
   JPEG (Sec. III-C): FF++ c0 videos are lossless re-encodes of YouTube videos that were already
   lossily compressed, so block-coding traces are present at every level. Therefore the paper's
   compressed-image setting is used for ALL levels: TV residual (Sec. III-B / IV-A) and exclusion +
   suppression of the kN/8 distances. This is also an identical feature definition at c0/c23/c40.
   The positive control on 224 crops (resize factor ~0.64 with INTER_AREA, i.e. strongly
   anti-aliased downsampling) detected the expected distance in only ~16% of crops; the paper
   likewise reports low detectability for anti-aliased downsampling (Tab. V-VI), so this control is
   weak by construction and is reported, not used as a pass/fail gate.

5. **H.264 macroblock grid (fix added 2026-12-02; original results kept).** The kN/8 rule removes the
   8x8 grid but not the 16x16 H.264 macroblock grid: on main50 c0, 80-84% of the detections on real,
   Deepfakes and Face2Face crops (63% FaceSwap) had d* within 1 px of an odd multiple of N/16, where
   about 5% would be expected by chance; NeuralTextures detections fall there at chance level. The fix
   is `jpeg_block: 16`: all k N/16 (k = 1..15) are excluded from the local-maximum windows and
   post-suppressed by +-3, the same rule as for kN/8 - and the grid the authors' reference code
   excludes (multiples of N/16). Cost: with +-3 around 15 positions roughly a third of the distances of a
   ~300 px crop can no longer be tested, so genuine resampling at those distances is lost as well.
   Run as a separate setting (`configs/{main50,compression50}_grid16.yaml`, `scripts/slurm/grid16_fix.sbatch`,
   outputs in `resampling_grid16/`, `evaluation_grid16/`, `combination_grid16/`); before/after comparison:
   `scripts/grid16_comparison.py`; results in the final report, Section II.14.

## 5. Reference-implementation check (run 2026-11-08, SLURM job 64307)

Authors' code (li-yanhao/ird @ 26c4a21, env `ird-ref`) vs ours on baboon / baboon_666 / pashmina /
pashmina_720, preprocessing rt and none, single-axis and cross-validated curves (16 curves).
Outputs: `reports/reference_check/` (reference_curves.npz, reference_comparison.csv, reference_curves.png).

- `official_code`: same min log10 NFA, same d*, same number of NFA < 1 distances in all 16 curves; curves
  differ at 1-3 distances per curve (max 0.50 log10 NFA), all non-significant - one-count ties in the
  local-maximum test (FFT vs direct correlation rounding). **Acceptance met.**
- `paper`: same peaks on the resampled images (154 / 512 on baboon_666, 80 on pashmina_720), NFA 1.2-1.8
  orders of magnitude less extreme (A2-A8). Spurious single-axis minimum on pashmina with no preprocessing
  (-12.6 at d = 54), reduced to -0.88 by cross-validation; not a setting used on FF++.
- Decisions at the reference thresholds identical for all three implementations on all 8 image/preprocessing cases.
- Not covered: TV preprocessing (authors' C++ program, not built).
