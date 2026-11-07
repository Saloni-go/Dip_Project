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
