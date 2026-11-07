# Spatial-domain branch: Laplacian pyramid residuals and gradients

## Relation to the reference paper

Zhang et al. (2025), **MLPN**, fuse five-scale Laplacian residuals of the face image with
five-scale XceptionNet features, pass them through SPPFCSPC and upsampling, and predict a
manipulation mask. **This branch implements only the classical image-processing part**:
the multi-scale Laplacian residuals (plus Sobel gradients and the Laplacian operator at the
same scales) are computed and summarised by explicit statistics, which are compared between
matched real and manipulated crops. There is no XceptionNet, no fusion, no mask prediction and
no training; the MLPN architecture is **not** reproduced.

## Input

224x224 RGB face crops from `ffpp_dip.faces` (MTCNN box x1.3, square, resized). Default channel:
BT.601 luma `Y = 0.299 R + 0.587 G + 0.114 B` in float (0-255). R, G, B can be added
(`spatial.channels`).

## Pyramids (`spatial/pyramid.py`)

| Symbol | Definition |
|---|---|
| G_0 | the channel image |
| G_{k+1} | `cv2.pyrDown(G_k)`: 5x5 binomial blur w = (1/256)[1 4 6 4 1]^T[1 4 6 4 1], keep every 2nd row/column, `BORDER_REFLECT_101` |
| L_k | G_k - `cv2.pyrUp(G_{k+1}, size(G_k))` (zero insertion + blur with 4w), k = 0..n-1 |

`n_levels = 5` (MLPN's five scales): residuals 224, 112, 56, 28, 14 px; G_5 = 7x7 low-pass.
Reconstruction G_k = L_k + pyrUp(G_{k+1}) is exact. L_0 holds the finest detail (about the top
octave of spatial frequencies), each further level one octave lower.

## Gradients and Laplacian (`spatial/gradients.py`), on every G_k, k = 0..n-1

| Map | Definition |
|---|---|
| g_x, g_y | `cv2.Sobel(G_k, CV_64F, 1,0 / 0,1, ksize=3)`, kernel [1 2 1]^T[-1 0 1] |
| gradmag | sqrt(g_x^2 + g_y^2) |
| theta | atan2(g_y, g_x) mod pi (gradient direction, 0-180 deg; 0 = vertical edge) |
| lapresp | `cv2.Laplacian(G_k, CV_64F, ksize=1)` = kernel [[0,1,0],[1,-4,1],[0,1,0]] |

## Statistics (`spatial/features.py`)

Computed on each map after removing `stat_border` = 2 pixels at every border (K = remaining pixels):

| Stat | Definition |
|---|---|
| `mean` | (1/K) sum x_i |
| `var` | (1/K) sum (x_i - mean)^2 (population) |
| `std` | sqrt(var) |
| `abs_mean` | (1/K) sum abs(x_i) |
| `energy` | (1/K) sum x_i^2 (mean energy per pixel) |
| `log_energy`, `rms` | log10(energy + 1e-12), sqrt(energy) |
| `max_abs` | max abs(x_i) |
| `skew`, `kurtosis` | third standardized moment; fourth standardized moment - 3 (biased estimators) |
| `p01 ... p99`, `iqr` | percentiles (linear interpolation); p75 - p25 |
| `hist_entropy` | -sum p_j log2 p_j of a fixed-range 64-bin histogram (gauss [0,255], lpyr [-32,32], gradmag [0,256], lapresp [-64,64]; out-of-range values in the end bins) |
| `energy_share` (lpyr) | sum L_k^2 / sum over all scales of sum L_j^2 - where the residual energy sits across scales |
| `edge_density_t<T>` (gradmag) | fraction of pixels with gradmag > T, T in {32, 128} |
| `edge_tail_mean` (gradmag) | mean gradmag over pixels >= the map's 90th percentile |
| `ori_h<i>` (gradmag) | magnitude-weighted share of orientation bin i (8 bins over 0-180 deg; pixels with gradmag < 4 get weight 0) |
| `ori_entropy` | normalised entropy of that histogram (1 = isotropic) |
| `ori_dominant_frac` | largest bin share |
| `ori_axis_frac` | weight within 22.5 deg of 0 or 90 deg (axis-aligned structure) |
| `ori_coherence` | structure-tensor coherence sqrt((Jxx-Jyy)^2 + 4Jxy^2)/(Jxx+Jyy), J summed over the map |

Columns: `sp_<channel>_<map><k>_<stat>`, e.g. `sp_Y_lpyr0_energy`, `sp_Y_gradmag2_edge_density_t32`.
Fixed-range histograms are stored per crop in NPZ (`hist_gauss`, `hist_lpyr`, `hist_gradmag`,
`hist_lapresp`; [N, channels, levels, 64]). Accumulated maps (first channel): mean |L_k| and
|grad G_k| per category, and mean paired |map_fake| - |map_real| per method and scale.

## Comparison (`spatial/compare.py`)

Same paired design and statistics as the wavelet branch (`stats/effects.py`; definitions in
`docs/wavelet_features.md`): matched `match_key` pairs, d = fake - real, paired d_z (primary),
Cohen's d, Cliff's delta, Wasserstein-1, Wilcoxon / t / KS / Mann-Whitney, BH-FDR per method,
at frame and video level. `scale_profile.csv` adds, per method, map and scale, the median paired
log2(E_fake / E_real) with IQR, the share of pairs with higher fake energy, the energy d_z and the
mean edge-density change - the per-scale answer to "where do manipulations alter edges and
local structure".

## Files

| File | Purpose |
|---|---|
| `src/ffpp_dip/spatial/pyramid.py` | channel extraction, Gaussian/Laplacian pyramids, reconstruction |
| `src/ffpp_dip/spatial/gradients.py` | Sobel, gradient magnitude/orientation, Laplacian, orientation statistics |
| `src/ffpp_dip/spatial/features.py` | map construction per crop, statistics, edge stats, feature catalog |
| `src/ffpp_dip/spatial/branch.py` | per-shard extraction for the shared runner, accumulated maps |
| `src/ffpp_dip/spatial/compare.py` | paired comparison tables and per-scale profile |
| `src/ffpp_dip/spatial/plots.py` | pyramid / residual / gradient examples, distributions, scale profiles, heatmaps, mean maps |
| `src/ffpp_dip/viz/common.py` | shared plotting helpers (legend, boxes, heatmap, top-feature bars) |
| `scripts/spatial_analysis.py`, `scripts/slurm/spatial_analysis.sbatch` | CLI and SLURM job |
| `configs/spatial.yaml` | branch settings |
