### II.8 Distribution distances: Wasserstein-1 and effect size

For every feature, method and level the 1-D Wasserstein-1 distance between the real and fake distributions was computed at frame level and at video level (video means), normalised by the standard deviation of the real values so that features are comparable. Main study, c0:

| Median normalised W1 (frame level) | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|
| Wavelet - all / supported features | 0.09 / 0.17 | 0.07 / 0.09 | 0.07 / 0.14 | 0.18 / 0.27 |
| Spatial - all / supported | 0.09 / 0.18 | 0.07 / 0.09 | 0.08 / 0.14 | 0.03 / 0.09 |
| Resampling - all / supported | 0.07 / 0.08 | 0.20 / 0.20 | 0.16 / 0.16 | 1.07 / 1.61 |
| Colour - all / supported | 0.06 / 0.19 | 0.05 / 0.07 | 0.06 / 0.14 | 0.06 / 0.30 |

- W1 and the standardised effect size tell the same story (Spearman correlation between W1 and |d_av| over all features: 0.88): the real and fake distributions are typically shifted by 0.1-0.3 real standard deviations. The one large distance is the resampling family for NeuralTextures (median 1.6; the minimum log10 NFA distribution moves by about two real SDs).
- The largest single colour distances are high-pass kurtosis of the chrominance channels for NeuralTextures (b, Cb, a, Cr: 4.5-6.0 SDs), driven by the tails: real and fake medians stay close, which is why these features are not "supported" despite the large W1.
- Compression shrinks the distances: for the features supported at c0 the median normalised W1 falls from 0.126 (c0) to 0.090 (c23) and 0.074 (c40).
- Three features have a real-value standard deviation of almost exactly zero (e.g. the median of the G-LH coefficients), so their normalised W1 is meaningless; they are excluded from rankings.

### II.9 Histogram comparisons (colour)

The colour branch stores a fixed-bin histogram of every channel and every high-pass residual per crop. For each matched real/fake pair we computed chi-square, Hellinger, Jensen-Shannon (JS) and earth mover's (EMD) distances and compared them with a real-vs-real baseline: the distance between consecutive sampled frames of the same original video. A ratio above 1 means the fake differs from its own original frame more than two frames of the real video differ from each other.

| Median ratio to the real-vs-real baseline (JS) | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|
| Channel values (raw) - chrominance | 1.90 | 0.23 | 1.48 | 0.50 |
| Channel values (raw) - luminance | 1.23 | 0.43 | 2.18 | 0.53 |
| High-pass residuals - chrominance | 0.49 | 0.84 | 0.77 | 5.77 |
| High-pass residuals - luminance | 0.89 | 0.68 | 0.69 | 3.13 |

- NeuralTextures changes the fine-scale colour texture: its residual histograms differ from the original 3-6 times more than consecutive real frames do (Cb residual 10x, Cr 8x), while its raw colour histograms are closer to the original than consecutive frames are.
- Deepfakes and FaceSwap change the colour values themselves (raw chrominance for Deepfakes - Cr 2.3x, b 2.0x; raw luminance for FaceSwap - L 2.3x, Y 2.2x): the swapped face carries the source person's skin tone and brightness, while the residual texture stays within normal frame-to-frame variation.
- Face2Face stays below the baseline in raw histograms (it keeps the target's own face and colours) and changes the chrominance residuals slightly (Cr 1.7x, Cb 1.5x).
- Chi-square, Hellinger and EMD give the same ordering (NeuralTextures residuals: chi-square 4.7x, Hellinger 2.2x, EMD 2.7x).

![Median paired histogram distance of each colour channel / residual relative to the real-vs-real baseline (log2 ratio), main study.](figures/main50/hist_distance_ratio.png)

### II.10 Where the resampling detector fires: locations of significant spectral correlations

Besides the strength (NFA), the method gives the location of the most significant correlation, d*/N, which for a genuinely resampled image is determined by the resampling factor (d = +-M mod N).

| Detected crops (c0, epsilon = 1) | Real | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|---|
| Number of detected crops | 134 | 97 | 55 | 65 | 480 |
| d*/N at an odd multiple of 1/16 (chance 8%) | 84% | 87% | 86% | 65% | 8% |
| d*/N median (IQR) | 0.51 (0.31-0.69) | 0.31 (0.31-0.69) | 0.31 (0.31-0.69) | 0.35 (0.31-0.69) | 0.36 (0.24-0.64) |

- In real crops and in Deepfakes, Face2Face and FaceSwap crops the detections are almost all at d/N = 3/16, 5/16, 11/16, 13/16: the 16 x 16 macroblock grid of the H.264 encoding of the FF++ sources. The paper's JPEG handling removes the 8 x 8 grid distances (kN/8, the even multiples of N/16) but not the odd ones. These detections are coding traces, not manipulation traces - explaining why these methods are "resampled" no more often than real crops. Extending the suppression to all multiples of N/16 is a natural refinement for H.264 video.
- NeuralTextures detections are spread continuously (folded position min(d/N, 1 - d/N): median 0.28, IQR 0.20-0.36), at the grid positions only at chance level, and always at the same ratio in both axes (100% of detections) - the signature of a genuine, aspect-preserving resampling with a scale that varies between and within videos. This matches NeuralTextures' pipeline, which re-renders a region around the face and scales it back into the frame. The fraction of frames flagged varies strongly between videos (median 59%, 10th-90th percentile 0-97%).

![d*/N of detected crops per category (native crops, main study). Real, Deepfakes, Face2Face and FaceSwap peak at the 1/16 grid; NeuralTextures is spread out.](figures/main50/d_ratio_native.png)

### II.11 Are these properties useful for classification?

The proposal's research question asks which low-level properties differ "enough to be useful for classification". Without training a classifier (outside the scope set for this project), single-feature separability answers it directly. Two measures are reported for the 1,771 supported features:

- unpaired AUC = probability that a random fake frame has a larger value than a random real frame (the situation of a detector that sees one image);
- paired AUC = share of matched pairs in which the fake frame is larger than its own original frame (requires the original - an upper bound, not a usable detector).

| Supported features (main study, c0) | median abs(AUC - 0.5) | share with AUC >= 0.7 or <= 0.3 |
|---|---|---|
| Unpaired AUC (one image, no reference) | 0.04 | 0.1% (2 of 1,771) |
| Paired AUC (fake vs its own original) | 0.27 | 66% have abs(paired AUC - 0.5) >= 0.2 |

| Best single features (unpaired AUC) | Method | AUC | Paired AUC | Overlap |
|---|---|---|---|---|
| Spatial: 1st percentile of fine-scale gradient magnitude | NeuralTextures | 0.71 | 0.87 | 0.59 |
| Colour: Cr high-pass residual kurtosis | Face2Face | 0.70 | 0.79 | 0.68 |
| Colour: Cr high-pass residual kurtosis | FaceSwap | 0.68 | 0.70 | 0.83 |
| Resampling: detected (epsilon = 1) | NeuralTextures | 0.67 | 0.67 | 0.65 |
| Wavelet: 1st percentile of B-LH coefficients | Deepfakes | 0.61 | 0.71 | 0.78 |

Answer: individually, no low-level property separates real from fake frames well - the best single features reach an AUC of about 0.7, most supported features 0.5-0.55. The same features do distinguish a fake from its own original in most matched pairs (paired AUC far from 0.5), i.e. the manipulation does leave consistent traces, but these traces are smaller than the natural variation between videos. The properties most worth passing to a learned detector, by family and method, are: fine-scale gradient and Laplacian statistics (NeuralTextures, Face2Face), chrominance residual statistics (all methods, strongest for NeuralTextures and Face2Face), the HH wavelet band (FaceSwap, NeuralTextures) and, for uncompressed NeuralTextures, the resampling NFA - each from a different family, so their combination is more promising than any of them alone. Their usefulness falls with compression (Section II.6).

### II.12 Verification against the authors' reference implementation (resampling branch)

Our resampling detector was written from the paper (Li et al. 2025). To check that it computes the same quantities as the authors' own code, both were run on the authors' example images (github.com/li-yanhao/ird, commit 26c4a21, run unmodified in a separate environment and used only as an oracle; script scripts/validate_resampling_vs_reference.py, outputs in reports/reference_check/). Cases: baboon (512 x 512 original), baboon_666 (the same image upsampled 512 -> 666; theory predicts peaks at 666 - 512 = 154 and 512), pashmina (800 x 800 original JPEG) and pashmina_720 (800 -> 720 JPEG; predicted peaks 80 and 640), each with rank-transform ("rt") and no preprocessing, for the single-axis NFA curve (all distances d) and the bidirectional cross-validated curve used for decisions. Our detector was run in both variants: official_code (reproduces the reference code's behaviour) and paper (our default, follows the paper text where it differs, Section docs/resampling_method.md A2-A8). TV preprocessing could not be compared: in the authors' repository it is a separate C++ program.

Cross-validated curve - minimum log10 NFA and the distance where it occurs (negative = significant at epsilon = 1):

| Image | Preproc. | Authors' code | Ours, official_code | max abs. difference (log10 NFA) | Ours, paper |
|---|---|---|---|---|---|
| baboon (original) | rt | 0.77 at d = 223 | 0.77 at d = 223 | 0.000 | 1.23 at d = 223 |
| baboon (original) | none | 0.77 at d = 120 | 0.77 at d = 120 | 0.000 | 1.23 at d = 120 |
| baboon_666 (resampled) | rt | -55.78 at d = 512 | -55.78 at d = 512 | 0.166 | -54.01 at d = 512 |
| baboon_666 (resampled) | none | -52.21 at d = 154 | -52.21 at d = 154 | 0.000 | -50.48 at d = 154 |
| pashmina (original JPEG) | rt | -0.20 at d = 490 | -0.20 at d = 490 | 0.000 | 0.94 at d = 48 |
| pashmina (original JPEG) | none | -0.86 at d = 59 | -0.86 at d = 59 | 0.287 | -0.88 at d = 748 |
| pashmina_720 (resampled JPEG) | rt | 0.92 at d = 72 | 0.92 at d = 72 | 0.000 | 1.39 at d = 265 |
| pashmina_720 (resampled JPEG) | none | -23.30 at d = 80 | -23.30 at d = 80 | 0.000 | -22.06 at d = 80 |

Results.

- **official_code vs the authors' code:** identical minimum NFA, identical best distance and identical number of significant distances in all 16 curves (8 cross-validated, 8 single-axis). The curves differ at only 1-3 of 512-800 distances per curve (largest difference 0.50 in log10 NFA on the single-axis curves), always at non-significant distances (log10 NFA > 0.7). Each is one count of the binomial test, from correlation values that tie and are broken differently by our FFT-based correlation and the authors' direct computation. These differences never change a decision.
- **paper variant:** finds the same resampling peaks (154 / 512 for baboon_666, 80 for pashmina_720) with NFA values 1.2-1.8 orders of magnitude less extreme than the reference. This is the expected effect of the documented differences (strict-inequality rank transform, local-maximum count excluding the tested distance's own neighbours). On the original pashmina JPEG without preprocessing its single-axis curve has a spurious minimum (log10 NFA -12.6 at d = 54, reference -0.86 at d = 62) that cross-validation reduces to -0.88. "No preprocessing" is not a setting we use: our FF++ analysis uses the rank transform on c0 and TV on c23/c40.
- **Decisions:** at the reference code's thresholds (log10 NFA < -5 for rt, < -17 for none) all three implementations call exactly the two resampled images resampled (baboon_666 with both preprocessings, pashmina_720 without) and both originals not resampled. At epsilon = 1 the authors' code and official_code give weak false alarms on the original pashmina JPEG (-0.20 and -0.86); the paper variant gives one (-0.88).

Conclusion: the core of our implementation (preprocessing, DFT patch correlations, local-maximum counting, NFA, cross-validation) reproduces the authors' code numerically when configured like it, and our default paper variant detects the same resampling with slightly more conservative NFA values. The FF++ resampling results in Sections II.5-II.10 therefore reflect the method itself and not an implementation error.

![log10 NFA(d) of the cross-validated curve on the authors' example images: authors' code (black), ours with variant official_code (orange, dashed; on top of the black curve) and ours with variant paper (blue). Dotted line: epsilon = 1.](reference_check/reference_curves.png)
