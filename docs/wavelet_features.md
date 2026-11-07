# Frequency-domain branch: Haar wavelet features

## Relation to the reference paper

Marini et al. (2026) preprocess faces (MTCNN, box x1.3, square crop, 224x224), apply a
**one-level 2D Haar DWT to each RGB channel**, stack the 12 sub-bands (LL, LH, HL, HH per
channel; 112x112 each) and train a modified **ResNet-50** to classify real vs fake.

This project keeps the preprocessing and the decomposition only:

| | Marini et al. | This branch |
|---|---|---|
| Input | 224x224 RGB face crop | same (`ffpp_dip.faces`) |
| Transform | 1-level Haar DWT per channel, 12 sub-bands | same (`wavelet/transform.py`) |
| Representation | 12x112x112 tensor -> CNN | explicit statistics per sub-band |
| Output | real/fake prediction | effect sizes and distances real vs each manipulation |
| Learning | ResNet-50 training | none |

`stack_12_channels()` reproduces the paper's 12-channel layout for reference only.

## Decomposition

`pywt.dwt2(x, "haar", mode="periodization", axes=(1, 2))` returns `(cA, (cH, cV, cD))`.
Naming (first letter: filter along x/columns, second: along y/rows):

| Band | pywt | Filters (x, y) | Responds to |
|---|---|---|---|
| LL | cA | low, low | local mean (approximation) |
| LH | cH | low, high | horizontal edges |
| HL | cV | high, low | vertical edges |
| HH | cD | high, high | diagonal detail, fine texture, noise |

For a 2x2 block `[[a, b], [c, d]]`: LL = (a+b+c+d)/2, LH = (a+b-c-d)/2, HL = (a-b+c-d)/2,
HH = (a-b-c+d)/2 (detail signs follow pywt's filter convention). The orthonormal Haar
transform preserves energy (Parseval): `sum LL^2 + sum LH^2 + sum HL^2 + sum HH^2 = sum pixel^2`.
Input is the uint8 RGB crop converted to float (0-255), so LL is in [0, 510] and detail
coefficients in [-255, 255].

## Features (per crop, channel c in {R, G, B}, band b in {LL, LH, HL, HH})

Let x_1..x_K be the K = 112x112 = 12544 coefficients of (c, b).

| Stat | Definition |
|---|---|
| `mean` | (1/K) sum x_i |
| `var` | (1/K) sum (x_i - mean)^2 (population, ddof = 0) |
| `std` | sqrt(var) |
| `energy` | (1/K) sum x_i^2 - mean energy per coefficient (= var + mean^2) |
| `log_energy` | log10(energy + 1e-12) |
| `energy_rel` | sum_i x_i^2 / sum over all four bands of c of sum x^2 (share of the channel's total energy; denominator = sum of squared pixels) |
| `energy_rel_detail` | sum_i x_i^2 / (energy sums of LH + HL + HH); detail bands only |
| `abs_mean` | (1/K) sum abs(x_i) |
| `max_abs` | max abs(x_i) |
| `skew` | (1/K) sum ((x_i - mean)/std)^3 |
| `kurtosis` | (1/K) sum ((x_i - mean)/std)^4 - 3 (excess; 0 for Gaussian, large for sparse detail bands) |
| `p01 ... p99`, `iqr` | percentiles of x (linear interpolation); iqr = p75 - p25 |
| `near_zero_frac` | fraction of abs(x_i) < 1 (detail-band sparsity); detail bands only |
| `hist_entropy` | -sum_j p_j log2 p_j of a fixed-bin histogram (128 bins; LL on [0, 510], detail on [-64, 64], out-of-range values in the end bins) |

Columns: `wav_<channel>_<band>_<stat>` (e.g. `wav_G_HH_energy`), so channel-wise and
sub-band-wise values stay separate (12 sub-bands x ~20 stats). Per-crop histograms are kept in
NPZ (`hist`, shape [N, 3, 4, 128]).

## Comparison

Pairs: a manipulated crop and the real crop with the same `match_key` (same target video,
same frame index, same crop window). Per method (Deepfakes, Face2Face, FaceSwap, NeuralTextures)
and feature, with d = fake - real:

| Quantity | Definition |
|---|---|
| `d_z` | mean(d) / sd(d) - paired standardized mean difference (primary effect size) |
| `cohens_d` | (mean_fake - mean_real) / pooled sd |
| `cliffs_delta` | P(fake > real) - P(fake < real), in [-1, 1] |
| `wasserstein`, `wasserstein_norm` | 1-D Wasserstein-1 distance between the real and fake samples; and divided by sd(real) |
| `p_wilcoxon`, `p_ttest_paired` | paired tests of d against 0 |
| `p_ks`, `p_mannwhitney` | unpaired distribution / location tests |
| `q_wilcoxon`, `q_ks` | Benjamini-Hochberg FDR within each method |
| energy log-ratio | log2(E_fake / E_real) per pair, summarised per method, channel and band |

Results are given at **frame level** and at **video level** (frames averaged per target video).
Frames from one video are correlated, so video-level p-values are the conservative reference.

## Files

| File | Purpose |
|---|---|
| `src/ffpp_dip/wavelet/transform.py` | Haar DWT of RGB crops, band naming, 12-channel stacking |
| `src/ffpp_dip/wavelet/features.py` | feature definitions, fixed-bin histograms, catalog |
| `src/ffpp_dip/wavelet/branch.py` | per-shard extraction for the shared runner, accumulates mean maps |
| `src/ffpp_dip/wavelet/compare.py` | paired real-vs-method comparison tables |
| `src/ffpp_dip/wavelet/plots.py` | example decompositions, distributions, energy plots, effect heatmaps, mean maps |
| `src/ffpp_dip/analysis/runner.py` | shared chunked/restartable branch runner (all four branches) |
| `src/ffpp_dip/stats/{paired,effects}.py` | shared pairing, effect sizes, distances, tests, FDR |
| `src/ffpp_dip/viz/style.py` | shared colours and plot style |
| `scripts/wavelet_analysis.py`, `scripts/slurm/wavelet_analysis.sbatch` | CLI and SLURM job |
| `configs/wavelet.yaml` | branch settings |

Outputs: `<outputs.dir>/wavelet/{shards/, features.parquet, summary.json, comparison/}` and
figures in `wavelet.plots.dir`.
