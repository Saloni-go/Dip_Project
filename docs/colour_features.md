# Colour-domain branch: luminance, chrominance and high-pass residuals

## Relation to the reference paper

Talib et al. (2025), *Chrominance and luminance: a study to detect deepfakes*, Sec. 3.1:
MTCNN face crops are converted with OpenCV to YCbCr, LAB and HSV; chrominance components
c = {a, b, Cb, Cr, H, S} and luminance components l = {L, Y, V} are each filtered with the high-pass
kernel of Eq. (2)-(3); chrominance residuals feed **ColorDense**, luminance residuals **LightDense**
(modified DenseNets + classifiers). Faces are resized to 128 x 128 (chroma) / 64 x 64 (luma) and
tiled for the networks.

| | Talib et al. | This branch |
|---|---|---|
| Face crops | MTCNN, resized 128/64, tiled | shared preprocessing: MTCNN, x1.3 square, 224 x 224 (no tiling; resizing/tiling only served the network inputs) |
| Colour spaces | OpenCV YCbCr, LAB, HSV | same (plus RGB for reference) |
| Channel split | chroma {a,b,Cb,Cr,H,S}, luma {L,Y,V} | same, analysed and FDR-corrected separately |
| Filter | K = [[0,-1,0],[-1,4,-1],[0,-1,0]] | same kernel |
| Representation | residual images -> DenseNet | explicit statistics of channels and residuals |
| Output | real/fake classifier | paired real-vs-fake effect sizes and histogram distances |

ColorDense and LightDense are **not** reproduced: no DenseNet, no training, no classifier.

## OpenCV conventions (verified by `colour.spaces.check_conventions`, run at every start of the CLI)

| Space | OpenCV code | Channel order | 8-bit ranges | Formula |
|---|---|---|---|---|
| RGB | (stored crop) | R, G, B | 0-255 | - |
| YCbCr | `COLOR_RGB2YCrCb` | **Y, Cr, Cb** | 0-255 full range | Y = 0.299R + 0.587G + 0.114B; Cr = 0.713(R - Y) + 128; Cb = 0.564(B - Y) + 128 |
| Lab | `COLOR_RGB2Lab` (sRGB, D65) | L, a, b | L = 255 L*/100; a = a* + 128; b = b* + 128 | CIE L*a*b* |
| HSV | `COLOR_RGB2HSV` | H, S, V | H = deg/2 in [0, 180); S, V 0-255 | V = max(R,G,B); S = (V - min)/V |

Crops are RGB, so the `RGB2*` codes are used (using `BGR2*` would swap R and B). `precision: uint8`
uses OpenCV's 8-bit path (rounded outputs); `precision: float` converts float RGB/255 and maps the
results to the same units without rounding. Self-check values: pure red -> Cr = 255, Cb ~ 85, H = 0;
white -> L = 255, a = 128; grey -> Cr = Cb = 128; green -> H = 60; blue -> H = 120; V = max(R,G,B).

**Ambiguity (luminance weights).** Eq. (1) of the paper gives Y = 0.212R + 0.7152G + 0.0722B
(Rec. 709 / CIE), but the Y the paper extracts with OpenCV's YCbCr uses BT.601 (0.299, 0.587, 0.114).
Default: OpenCV's Y. The Eq. (1) version is available as channel `Y709`.

**Hue.** H is an angle (H = 0 and 179 are neighbours) and is undefined for S = 0 (OpenCV returns
0). The paper filters H linearly; that is kept as is. Additionally: circular mean, resultant length
and circular std of H over pixels with S >= 20, and optionally (`hue_mode: circular`) a wrap-aware
residual `hpc`.

## High-pass residual

| Item | Choice |
|---|---|
| Filter type | linear, isotropic second-difference high-pass (negative 4-neighbour Laplacian), zero DC gain |
| Kernel | `[[0,-1,0],[-1,4,-1],[0,-1,0]]` (paper Eq. 2-3) |
| Implementation | `cv2.filter2D(channel_float64, cv2.CV_64F, K)`; correlation = convolution (K symmetric); no clipping |
| Border handling | `cv2.BORDER_REFLECT_101` (paper does not specify); `stat_border` = 2 px excluded from all statistics |
| Residual | R^c(x, y) = 4 I(x, y) - I(x-1, y) - I(x+1, y) - I(x, y-1) - I(x, y+1); signed, 8-bit units |

## Statistics (columns `col_<group>_<channel>_<map>_<stat>`)

Over the crop minus the border (K pixels), for raw channels (`raw`) and residuals (`hp`):
mean, population var, std, skew, excess kurtosis, percentiles p01-p99, iqr, and `hist_entropy`
(Shannon entropy, bits, of a fixed 64-bin histogram: channel range for raw, [-64, 64] for residuals).
Residuals also: abs_mean, energy = (1/K) sum R^2, log_energy, p_abs95 (95th percentile of |R|).
Hue: circ_mean, circ_R, circ_std, hue_defined_frac. Cross-channel (group `cross`): Pearson
correlations Cb-Cr, a-b, Y-Cr, Y-Cb over pixels.

## Histogram distances (`stats/histograms.py`)

p, q = normalised histograms. chi2 = 0.5 sum (p-q)^2/(p+q); Bhattacharyya = -ln sum sqrt(pq);
Hellinger = sqrt(1 - sum sqrt(pq)); intersection distance = 1 - sum min(p,q); KL(p||q) with eps 1e-10;
Jensen-Shannon (natural log); EMD = sum |cumsum p - cumsum q| * bin width.
Computed (a) between each matched real and fake crop, reported against a **real-vs-real baseline**
(consecutive sampled frames of the same original video), and (b) between pooled histograms of all
real crops and all crops of each method.

## Comparison

Matched pairs by `match_key` (same target video, same frame index, same crop window). Paired
statistics as in the other branches (d_z, Cohen's d, Cliff's delta, Wasserstein-1, Wilcoxon/t/KS/MW).
**Luminance, chrominance, RGB and cross features are separate families:** BH-FDR within each
(group, method). `group_summary.csv` contrasts median/max |d_z| of luma vs chroma, raw vs residual.

## Files

| File | Purpose |
|---|---|
| `src/ffpp_dip/colour/spaces.py` | conversions, channel catalogue (space, group, range, circular), convention self-check |
| `src/ffpp_dip/colour/filters.py` | high-pass kernel, residual, circular hue residual, border trimming |
| `src/ffpp_dip/colour/features.py` | per-channel statistics, hue circular statistics, cross-channel correlations, histograms |
| `src/ffpp_dip/colour/branch.py` | per-shard extraction for the shared runner, residual mean maps |
| `src/ffpp_dip/colour/compare.py` | group-separated paired comparisons, histogram distances with baseline |
| `src/ffpp_dip/colour/plots.py` | channel and residual examples, pooled histograms, luma-vs-chroma, heatmaps, distributions, mean maps |
| `src/ffpp_dip/stats/histograms.py` | shared histogram distances |
| `scripts/colour_analysis.py`, `scripts/slurm/colour_analysis.sbatch`, `configs/colour.yaml` | CLI, SLURM job, settings |
