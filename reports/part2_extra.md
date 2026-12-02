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

These peak locations explain the calls under the original rule. With N/16 suppression added in Section II.14, few genuine crops are flagged at any level (1.5%, 1.6%, 2.0%). NeuralTextures retains a broad distribution of c0 peaks at non-grid positions. At c23 and c40 its rate is close to that of genuine crops.

Besides the strength (NFA), the method gives the location of the most significant correlation, d*/N, which for a genuinely resampled image is determined by the resampling factor (d = +-M mod N).

| Detected crops (c0, epsilon = 1) | Real | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|---|
| Number of detected crops | 134 | 97 | 55 | 65 | 480 |
| d*/N at an odd multiple of 1/16 (chance 8%) | 84% | 87% | 86% | 65% | 8% |
| d*/N median (IQR) | 0.51 (0.31-0.69) | 0.31 (0.31-0.69) | 0.31 (0.31-0.69) | 0.35 (0.31-0.69) | 0.36 (0.24-0.64) |

Counting note: the odd-grid shares in this table and those in the before/after table of Section II.14 (80% for real and 5% for NeuralTextures crops at c0, counting peaks within +-1 px of an odd multiple of N/16) come from two separately computed tallies; they differ slightly but show the same pattern.

- In real crops and in Deepfakes, Face2Face and FaceSwap crops the detections are almost all at d/N = 3/16, 5/16, 11/16, 13/16: the 16 x 16 macroblock grid of the H.264 encoding of the FF++ sources. The paper's JPEG handling removes the 8 x 8 grid distances (kN/8, the even multiples of N/16) but not the odd ones. These detections are coding traces, not manipulation traces - explaining why these methods are "resampled" no more often than real crops. Extending the suppression to all multiples of N/16 is a natural refinement for H.264 video; it was carried out afterwards as a fix (Section II.14), keeping the results of this section unchanged.
- NeuralTextures detections are spread continuously (folded position min(d/N, 1 - d/N): median 0.28, IQR 0.20-0.36), at the grid positions only at chance level, and always at the same ratio in both axes (100% of detections) - the signature of a genuine, aspect-preserving resampling with a scale that varies between and within videos. This matches NeuralTextures' pipeline, which re-renders a region around the face and scales it back into the frame. The fraction of frames flagged varies strongly between videos (median 59%, 10th-90th percentile 0-97%).

![d*/N of detected crops per category (native crops, main study). Real, Deepfakes, Face2Face and FaceSwap peak at the 1/16 grid; NeuralTextures is spread out.](figures/main50/d_ratio_native.png)

### II.11 Are these properties useful for classification?

The proposal asks which low-level properties differ enough to be useful for classification. This section measures separability for each of the 1,771 supported features. Section II.13 evaluates how much information the features carry together.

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

Answer: individually, no low-level property separates real from fake frames well - the best single features reach an AUC of about 0.7, most supported features 0.5-0.55. The same features do distinguish a fake from its own original in most matched pairs (paired AUC far from 0.5), i.e. the manipulation does leave consistent traces, but these traces are smaller than the natural variation between videos. The properties most worth passing to a learned detector, by family and method, are: fine-scale gradient and Laplacian statistics (NeuralTextures, Face2Face), chrominance residual statistics (all methods, strongest for NeuralTextures and Face2Face), the HH wavelet band (FaceSwap, NeuralTextures) and, for uncompressed NeuralTextures, the resampling NFA - each from a different family, so their combination is more promising than any of them alone. Their usefulness falls with compression (Section II.6). Section II.13 tests the combination directly.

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

### II.13 Combining the four families, within and across compression levels

Section II.11 found that no single property separates real from fake frames well. Here we test whether the families become informative together, and how that changes with compression. This is the one place where the project fits a model; it is used only to measure how much information the features carry jointly, not as a proposed detector. Data: the compression study (50 target videos, identical crops at c0, c23 and c40; Section II.6), 20,544 crops, 1,120 features after dropping constant columns (wavelet 243, spatial 479, resampling 17, colour 381). Code: src/ffpp_dip/combination/, configs/compression50.yaml, scripts/slurm/combination.sbatch.

- Tasks: real vs each method (the method's fakes and the originals of the same targets) and real vs any fake.
- Models: L2 logistic regression on standardised features, regularisation chosen by an inner grouped cross-validation, on each family alone, on all families and on all families but one; gradient boosting (captures interactions) on all features; and, as the fair single-feature baseline, the feature with the largest |AUC - 0.5| selected inside each training fold (the 0.61-0.71 of Section II.11 were selected on all data and are therefore slightly optimistic).
- Evaluation without identity leakage: 5-fold cross-validation, repeated 3 times, with folds made of whole official split pairs {a, b} - the fake a_b shows b's face in a's video, so a, b and both fakes must be in the same fold. The same folds are used at every level, so a model trained on the c0 crops of four folds can be tested on the c23 / c40 crops of the fifth (cross-compression transfer).
- Reported: frame AUC (one crop at a time), video AUC (mean score of the 32 crops of a video), paired AUC (share of matched frames in which the fake scores above its own original); 95% intervals by cluster bootstrap over split pairs; a permutation null in which real/fake labels are shuffled between whole videos within split pairs (20 permutations, c0, logistic regression on all features).

| c0, frame AUC | Best single | Wavelet | Spatial | Resampling | Colour | All, logreg [95% CI] | All, boosting | Null 95th pct. |
|---|---|---|---|---|---|---|---|---|
| Deepfakes | 0.60 | 0.67 | 0.77 | 0.53 | 0.75 | 0.81 [0.76, 0.86] | 0.72 | 0.58 |
| Face2Face | 0.69 | 0.66 | 0.71 | 0.55 | 0.73 | 0.78 [0.73, 0.85] | 0.81 | 0.61 |
| FaceSwap | 0.68 | 0.66 | 0.67 | 0.55 | 0.70 | 0.75 [0.70, 0.81] | 0.78 | 0.58 |
| NeuralTextures | 0.67 | 0.70 | 0.82 | 0.67 | 0.94 | 0.94 [0.91, 0.97] | 0.96 | 0.56 |
| Real vs any fake | 0.61 | 0.66 | 0.73 | 0.53 | 0.81 | 0.77 [0.74, 0.81] | 0.76 | 0.56 |

- Weak features do become informative together. At c0 the combined models reach frame AUCs of 0.75-0.96 against 0.60-0.69 for the best single feature, and every observed AUC lies above all 20 permuted values (permutation-null mean 0.495-0.514, p = 1/21, the smallest value 20 permutations can give). Video AUCs are slightly higher (combined logistic regression 0.77-0.95) and paired AUCs are 0.95-1.00: the model scores the fake above its own original in almost every matched frame.
- Colour and spatial features carry most of the joint information. Leaving one family out of the logistic regression lowers the c0 frame AUC by 0.05-0.07 without colour for Face2Face, FaceSwap, NeuralTextures and real vs any fake, and by 0.07 without spatial features for Deepfakes; leaving out wavelet or resampling features changes it by at most 0.02, so their information is largely contained in the other two families. For real vs any fake, colour alone (0.81) is better than all families together (0.77): with four methods mixed, the extra 739 features add more variance than signal.
- The NeuralTextures result (0.94) does not rest on a single feature: the largest coefficients are the 1st percentile of the fine-scale gradient magnitude and the mean absolute high-pass residual of the Cr, Cb and a chrominance channels - the residual texture that Section II.9 found to differ 3-6 times more than between consecutive real frames. Summed coefficient magnitudes per family largely follow the number of features per family, except for NeuralTextures at c0 where colour carries 48% of the weight with 34% of the features; the leave-one-out comparison above is the better guide to each family's contribution.
- At c0, boosting and logistic regression are within each other's confidence intervals except for Deepfakes (0.72 vs 0.81): interactions between features add little beyond a linear combination.

![Frame AUC per configuration, task and compression level (dots: AUC of the repeat-averaged scores; bars: 95% cluster-bootstrap CI; dotted line: 0.5; dashed line: 95th percentile of the label-permutation null, c0).](figures/compression50/combination_featuresets.png)

| Frame AUC, within level: all families (logreg) / best single feature | c0 | c23 | c40 |
|---|---|---|---|
| Deepfakes | 0.81 / 0.60 | 0.73 / 0.60 | 0.72 / 0.60 |
| Face2Face | 0.78 / 0.69 | 0.63 / 0.57 | 0.59 / 0.55 |
| FaceSwap | 0.75 / 0.68 | 0.66 / 0.60 | 0.60 / 0.56 |
| NeuralTextures | 0.94 / 0.67 | 0.66 / 0.61 | 0.65 / 0.60 |
| Real vs any fake | 0.77 / 0.61 | 0.63 / 0.61 | 0.61 / 0.60 |

- Within a level, compression lowers the combined AUC from 0.75-0.94 (c0) to 0.63-0.73 (c23) and 0.59-0.72 (c40); the 95% intervals at c40 still exclude 0.5 for every task (lower bounds 0.56-0.68). Deepfakes is the most robust (0.72 at c40), in line with its wavelet, spatial and colour traces persisting to c40 (Section II.6); NeuralTextures loses most (0.94 to 0.66), as its strongest cues - chrominance residual texture and the resampling signature - are fine-scale details that H.264 quantisation removes. Resampling features alone are at chance from c23 on (0.49-0.53), as in Section II.6.
- Combining remains useful under compression: at c40 the combined model is above the best single feature for every task (by 0.01-0.12), but the absolute level is modest.

| Cross-compression transfer, frame AUC (logreg, all families) | train c0, test c40 | train c40, test c0 | train on all levels: test c0 / c23 / c40 |
|---|---|---|---|
| Deepfakes | 0.67 | 0.66 | 0.76 / 0.72 / 0.70 |
| Face2Face | 0.55 | 0.56 | 0.71 / 0.63 / 0.59 |
| FaceSwap | 0.56 | 0.56 | 0.69 / 0.63 / 0.59 |
| NeuralTextures | 0.59 | 0.61 | 0.84 / 0.69 / 0.62 |
| Real vs any fake | 0.58 | 0.52 | 0.74 / 0.64 / 0.61 |

- Models do not transfer across compression levels: trained on c0 and tested on c40 they fall to 0.55-0.67 (below the models trained on c40 itself for every task), and trained on c40 they are no better on c0. Compression therefore changes the form of the traces, not only their strength - consistent with the low concordance of feature values across levels in Section II.6. Training on all three levels together recovers most of the within-level performance at c23 and c40 at some cost at c0 (NeuralTextures 0.84 instead of 0.94).

![Cross-compression transfer of logistic regression on all features: rows = level of the training crops (mixed = all levels), columns = level of the test crops (always held-out split pairs); bold = within level.](figures/compression50/combination_transfer.png)

![Frame AUC against compression level per task: best single feature (dashed), each family alone (grey), all families (blue: logistic regression; black: boosting).](figures/compression50/combination_vs_compression.png)

Answer to the research question, revised: individually the properties are weak (Section II.11), but together they separate real from fake frames of unseen videos well at c0 (AUC 0.75-0.96, unseen identities, permutation-tested) - mainly through chrominance residual and multi-scale spatial statistics, with wavelet and resampling features largely redundant given those two. Under H.264 compression the joint information shrinks (0.59-0.72 at c40) and changes form, so a model must be trained on the compression level it is applied to. With 25 split pairs the intervals are about +-0.05; the comparison between families is more reliable than the exact AUC values.

### II.14 Fix: suppressing the H.264 macroblock grid in the resampling detector

Section II.10 showed that most resampling detections on real, Deepfakes, Face2Face and FaceSwap crops were caused by the 16 x 16 macroblock grid of the H.264 encoding, not by resampling: the paper's JPEG rule suppresses the distances k N/8 (the 8 x 8 grid) but not the odd multiples of N/16. As a fix, the detector was re-run with all multiples k N/16 (k = 1..15) excluded from the local-maximum windows and post-suppressed by +-3 - the same rule as for k N/8, and the grid that the authors' reference code itself excludes (resampling.jpeg_block = 16; everything else unchanged). The fix was run as a separate setting next to the original results, which are kept unchanged in Sections II.3-II.13: main study (c0, native crops and 224 positive control) and compression study (c0 / c23 / c40, native crops), followed by the same video-level statistics and the combination analysis of Section II.13. Configurations configs/main50_grid16.yaml and configs/compression50_grid16.yaml, comparison script scripts/grid16_comparison.py. The odd-grid share below counts detections whose most significant distance lies within +-1 px of an odd multiple of N/16 (expected by chance: about 5-8%).

| Crops detected (epsilon = 1), before -> after the fix | Real | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|---|
| c0 | 8.4% -> 1.5% | 6.1% -> 1.1% | 5.4% -> 1.0% | 4.1% -> 1.2% | 46.9% -> 42.8% |
| c23 | 9.8% -> 1.6% | 9.8% -> 1.4% | 10.2% -> 1.3% | 8.6% -> 1.5% | 15.7% -> 1.4% |
| c40 | 32.6% -> 2.0% | 33.5% -> 2.0% | 41.5% -> 2.1% | 33.1% -> 1.2% | 42.3% -> 2.0% |
| Detections at odd k/16 before the fix (c0 / c23 / c40) | 80 / 83 / 96% | 83 / 87 / 95% | 84 / 89 / 97% | 63 / 82 / 98% | 5 / 87 / 97% |

- The fix removes the codec false alarms: at every level and for every category without genuine resampling the detection rate falls to 1.0-2.1%, and no remaining detection lies on the grid. At the reference code's threshold no real or Deepfakes / Face2Face / FaceSwap crop is detected any more at any level (before: 0.3-15%).
- The NeuralTextures signature at c0 survives and becomes clearer: 91% of its detections remain (480 -> 438 crops; at the reference threshold 30.7% -> 26.6%), still spread over d*/N rather than on the grid, and against a real false-alarm rate of 1.5% instead of 8.4% its real-vs-fake effect grows (d_av of the detection indicator 1.00 -> 1.50, of the minimum log10 NFA -0.79 -> -0.85; both supported).
- The "unspecific" detector at c40 (Section II.6: 33-42% of all crops called resampled) and the apparent NeuralTextures excess at c23 (15.7% vs 9.8%) were entirely block-grid detections (87-98% on the odd k/16 positions). After the fix no method shows resampling evidence at c23 or c40 (1.2-2.1% everywhere): the NeuralTextures resampling trace is lost already at c23, as concluded in Section II.6, and the c40 result is now a clean null instead of an unspecific detector.
- The small c0 effects "fakes look less resampled than real" for Deepfakes, Face2Face and FaceSwap (Section II.3) were mostly grid artifacts: supported resampling features (of 17) fall from 10 / 14 / 14 to 5 / 0 / 4 (NeuralTextures 13 -> 13). Some small Deepfakes and FaceSwap differences in the continuous NFA values remain (e.g. minimum log10 NFA for Deepfakes, d_av = 0.15, supported). Over all families the number of supported c0 differences changes from 1,771 to 1,742; only resampling features changed.

| Combination (Section II.13), frame AUC, before -> after the fix | Deepfakes | Face2Face | FaceSwap | NeuralTextures | Real vs any fake |
|---|---|---|---|---|---|
| Resampling features only, c0 | 0.53 -> 0.53 | 0.55 -> 0.53 | 0.55 -> 0.55 | 0.67 -> 0.74 | 0.53 -> 0.54 |
| All four families, c0 | 0.81 -> 0.81 | 0.78 -> 0.76 | 0.75 -> 0.74 | 0.94 -> 0.95 | 0.77 -> 0.77 |
| All four families, c40 | 0.72 -> 0.72 | 0.59 -> 0.59 | 0.60 -> 0.60 | 0.65 -> 0.64 | 0.61 -> 0.62 |

- For NeuralTextures the resampling features alone become more informative (frame AUC 0.67 -> 0.74, video AUC 0.66 -> 0.83). Elsewhere the combined models change by at most 0.02, within their intervals. The one decrease, Face2Face at c0 (0.78 -> 0.76), shows that the grid-based resampling features had carried a little information about Face2Face: its fakes differ from their originals in the inherited block grid. That is a real difference between the videos, but a codec trace rather than resampling, and the fixed detector no longer measures it.

Costs and limitations of the fix:
- With +-3 suppression around 15 positions, roughly a third of the distances of a 300 px crop can no longer be tested, so genuine resampling at those distances is missed too. The positive control shows the cost: on the 224 crops with a known resize, the expected distance is the most significant one in 27-33% of crops instead of 39-48%, and detected at epsilon = 1 in 19-30% instead of 29-43%. A narrower suppression for the odd positions would recover part of this; it was not tried, to keep one rule for all grid positions.
- The rule assumes the grid is aligned with the 16-pixel period in the crop's frequency domain, which holds for any crop offset (a shift changes only the phase), but other codec periodicities (for example 4 x 4 transforms after rescaling) are not handled.

![Where the detections fall in the c0 native crops before (top, k N/8) and after (bottom, k N/16) the fix. Dotted lines: odd multiples of N/16; solid: multiples of N/8.](figures/main50/grid16_d_ratio.png)

![Share of crops called resampled (epsilon = 1) before (light) and after (hatched) the fix, per category and compression level, with Wilson 95% intervals.](figures/compression50/grid16_rates.png)

Conclusion of the fix: with H.264 grid suppression the resampling detector becomes specific (1-2% false alarms at every level, previously 8-33%), its one genuine finding - the NeuralTextures resampling signature in uncompressed video - is confirmed and strengthened, and the remaining resampling "effects" for the other methods and at c23 / c40 are shown to have been codec traces. The price is a lower sensitivity to genuine resampling at the suppressed distances. The original results are kept above for transparency; for resampling conclusions this section supersedes them.

### II.15 How many independent findings?

The original count of 1,771 supported c0 feature–method tests represents 765 clusters at the frame-level |rho| = 0.8 cutoff and about 414 effective dimensions. After the grid correction, 1,742 tests correspond to 745 frame-level clusters or 538 video-level clusters and about 401 effective frame-level dimensions. These are redundancy estimates within methods, and their units differ from the corrected significance counts.

Features within a family are strongly correlated (the same sub-band or residual summarised by mean, energy, percentiles, ...), so the counts of supported features overstate the number of independent findings. To quantify this, for every method the supported c0 features (after the fix of Section II.14) were correlated across matched frames - the difference between each fake frame and its own original frame, so that video content cancels and the correlation reflects how the manipulation moves features together - and summarised in two ways. Clusters: average-linkage hierarchical clustering on 1 - |Spearman rho|, cut at a mean within-cluster |rho| of 0.8 (0.5, 0.7, 0.9 as sensitivity) - columns 'Clusters 0.5' and 'Clusters 0.8' below, one representative per cluster (largest |d_av|). Effective number of independent tests M_eff (Galwey 2009): (sum of sqrt(eigenvalue))^2 / sum of eigenvalues of the correlation matrix - M for M uncorrelated features, 1 for one feature repeated. Frame-to-frame noise lowers correlations, so frame-level numbers are upper bounds; the same clustering on per-video mean differences (32-50 video pairs; M_eff is then capped by the number of pairs and not reported) gives lower values. Code: src/ffpp_dip/evaluation/independence.py, scripts/independent_findings.py.

| c0, after fix | Supported | Clusters 0.5 (frame / video) | Clusters 0.8 (frame / video) | M_eff (frame) | Median abs(rho) |
|---|---|---|---|---|---|
| Deepfakes | 316 | 40 / 27 | 85 / 62 | 54 | 0.51 |
| Face2Face | 688 | 152 / 76 | 356 / 272 | 180 | 0.13 |
| FaceSwap | 126 | 20 / 12 | 34 / 26 | 29 | 0.28 |
| NeuralTextures | 612 | 104 / 53 | 270 / 178 | 139 | 0.14 |
| All methods | 1,742 | 316 / 168 | 745 / 538 | 401 | |

- The 1,742 supported c0 differences correspond to about 400 independent dimensions (M_eff) and 540-750 groups of strongly correlated features (|rho| >= 0.8); grouping more loosely (|rho| >= 0.5) leaves 170-320. The feature counts therefore overstate the number of independent findings by a factor of about 2-4 - more for Deepfakes (316 features, about 54-85 independent) and FaceSwap (126, about 26-34) than for Face2Face and NeuralTextures, whose effects are spread over many weakly correlated features (median |rho| 0.13-0.14).
- Clusters rarely span families (2, 26, 4 and 23 of the |rho| >= 0.8 clusters for the four methods), so the four families measure largely different things - consistent with the leave-one-family-out results of Section II.13. Per family (frame level, |rho| >= 0.8): Deepfakes wavelet 128 -> 27, spatial 71 -> 20, colour 112 -> 38; Face2Face wavelet 154 -> 87, spatial 362 -> 190, colour 172 -> 105; FaceSwap wavelet 55 -> 12, colour 66 -> 21; NeuralTextures wavelet 177 -> 85, spatial 221 -> 92, colour 201 -> 115, resampling 13 -> 6.
- The largest independent effects are those already highlighted: the NeuralTextures resampling decision (a cluster of 6 resampling features, d_av 1.50), Cr / Cb high-pass residual kurtosis for Face2Face (d_av 0.72, 0.54) and FaceSwap (0.59), the fine-scale Laplacian response for Face2Face (-0.53), the B-channel high-pass residual for Deepfakes (-0.46).
- Under compression (compression study, same procedure): 1,742 / 1,550 / 1,229 supported features at c0 / c23 / c40 correspond to 745 / 687 / 492 clusters and M_eff 401 / 392 / 302, so the relative loss with compression is similar in independent findings and in raw counts. Before the fix of Section II.14 the c0 numbers were 1,771 supported, 765 clusters, M_eff 414.

None of this changes which differences are supported - multiple testing was already controlled, including under arbitrary dependence (Benjamini-Yekutieli) - but it gives the right scale for statements such as "1,742 differences": a few hundred independent findings, most of them small.

### II.16 Temporal analysis: consecutive frames

All previous sections analyse single frames 15-25 frames apart, so they cannot see how a face changes from one frame to the next. Because all four methods generate or edit the face frame by frame, frame-to-frame inconsistency is a natural candidate trace. Design (code src/ffpp_dip/temporal/, configs/temporal50.yaml and configs/temporal_compression50.yaml):

- Clips: 8 clips of 8 consecutive frames per video, centred in 8 equal segments of the common frame range, at identical frame indices in the original and in all its usable fakes (the same pairs as Part II).
- One crop window per clip: the face is detected once (MTCNN on the clip's middle frame of the original; first or last frame as fallback; 1.3x square, shifted inside the frame) and the same window is applied to all 8 frames of the original and of every fake - so there is no box jitter, and real and fake clips are pixel-aligned. For c23 / c40 the window comes from the c0 original, as in the compression study.
- Features on the 224 x 224 crops in YCrCb, in the face core (central half of the crop) and, as a control, in a ring around the face-box edge (outer 60-90% of the crop, mostly background and blending boundary): frame differences |I(t) - I(t-1)|; the second difference (flicker is not smooth in time, motion mostly is); the change of the high-pass residual (Talib kernel) - flicker of the fine texture; the residual after Farneback optical-flow motion compensation, |I(t) - warp(I(t-1))| - change not explained by motion; flow magnitude and smoothness; and the standard deviation and mean lag-1 change along the clip of 11 per-frame statistics (mean Y / Cr / Cb, high-pass energy, gradient, Laplacian, Haar HH). 42 temporal features (family temporal); the clip means of the same 11 per-frame statistics (family tstatic) serve as a static reference on exactly the same frames.
- Statistics and models as before: video-level sign-flip tests with BH / BY correction, and the cross-fitted combination analysis of Section II.13 with folds of whole split pairs. Unit = clip (8 per video). A pilot on 10 targets (5 split pairs) found the effects first; the full study repeats it on all 50 targets at c0, c23 and c40 (400 clips per level, all with a detected face).

| Supported temporal features (of 42), c0 / c23 / c40 | Deepfakes (50 pairs) | Face2Face (32) | FaceSwap (50) | NeuralTextures (32) |
|---|---|---|---|---|
| Supported (BH + CI) | 39 / 36 / 21 | 29 / 27 / 22 | 34 / 29 / 4 | 37 / 34 / 24 |
| Robust to arbitrary dependence (BY q < 0.05) | 39 / 34 / 16 | 22 / 15 / 16 | 33 / 28 / 3 | 31 / 28 / 21 |

| Effect size d_av (fake - real, video level), c0 / c23 / c40 | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|
| Cr texture flicker, face core (change of the Cr high-pass residual) | 1.99 / 0.36 / 0.10 | 1.90 / 0.06 / 0.09 | 2.52 / 0.62 / 0.15 | 1.89 / -0.20 / -0.03 |
| Brightness flicker, face core (lag-1 change of mean Y) | 2.60 / 2.14 / 0.71 | -0.18 / -0.19 / -0.24 | 0.61 / 0.32 / -0.05 | -0.26 / -0.19 / -0.16 |
| Change after motion compensation, face core | 1.57 / 1.08 / 0.02 | -0.51 / -0.45 / -0.39 | 1.53 / 1.04 / 0.19 | -0.34 / -0.49 / -0.30 |
| Control: Cr change in the ring around the face | 0.01 / 0.05 / 0.03 | 0.02 / 0.03 / 0.01 | 0.04 / 0.05 / 0.04 | 0.54 / -0.01 / 0.01 |

- Consecutive frames reveal a trace that single frames miss, and it is the first trace common to all four methods: the fine chrominance texture of the face flickers from frame to frame (d_av 1.9-2.5 at c0; the fake clip has the larger change in 97-100% of matched clips). In the single-frame analysis no feature differed consistently for all four methods (Section II.5).
- The traces differ by method in an interpretable way. Deepfakes and FaceSwap, which synthesise a new face in every frame, also flicker in brightness or colour and change more than motion explains (Deepfakes: brightness 2.60, colour 1.67, motion-compensated change 1.57; FaceSwap: colour 1.84, motion-compensated change 1.53). Face2Face and NeuralTextures, which re-render the target's own face, are smoother than the real video in brightness and after motion compensation (negative d_av) - while still flickering in fine chroma texture.
- The control behaves as expected: in the ring around the face the fakes change no more than the real video (|d_av| <= 0.07 for Deepfakes, Face2Face, FaceSwap), so the effect is confined to the manipulated face and is not a whole-frame encoding difference. NeuralTextures is the exception at c0 (0.54), consistent with its re-rendering of a larger region seen in the resampling analysis (Section II.14).
- Compression: H.264 at c23 removes most of the fine chroma-texture flicker (its quantisation removes exactly those high frequencies), but the brightness flicker of Deepfakes (2.14) and the motion-compensated change of Deepfakes and FaceSwap (1.08, 1.04) persist. At c40 only Deepfakes keeps a clear trace (brightness flicker, 0.71); Face2Face and NeuralTextures keep their smaller "too smooth" signature (-0.3 to -0.4).

| Clip AUC, temporal / static | Deepfakes | Face2Face | FaceSwap | NeuralTextures | Real vs any fake |
|---|---|---|---|---|---|
| c0 | 0.99 / 0.84 | 0.98 / 0.80 | 0.99 / 0.82 | 0.98 / 0.68 | 0.99 / 0.73 |
| c23 | 0.98 / 0.77 | 0.72 / 0.65 | 0.92 / 0.65 | 0.68 / 0.62 | 0.80 / 0.64 |
| c40 | 0.84 / 0.77 | 0.66 / 0.63 | 0.69 / 0.58 | 0.68 / 0.61 | 0.67 / 0.65 |

- Clip AUC from the Section II.13 procedure (logistic regression, folds of whole split pairs), temporal features / clip means of the same per-frame statistics. On the same frames, the temporal features separate fake from real clips of unseen identities far better than the clip means of the same per-frame statistics, at every level (c0: 0.98-0.99 vs 0.68-0.84; every observed AUC above all 20 label-permutation values, whose 95th percentile was 0.55-0.61). Adding the static features to the temporal ones changes the AUC by at most 0.03 (up or down).
- Compared with the single-frame combination of all four families (Section II.13: 0.75-0.94 at c0, 0.59-0.72 at c40), a short clip of 8 frames carries more information at every level - but the comparison is not like for like (a clip contains 8 frames, a frame-level model sees one).
- As for single frames, a temporal model trained on c0 does not transfer to c40 (0.50-0.67); trained on c23 it still recognises c0 Deepfakes and FaceSwap clips (0.99, 0.98).

![Key temporal effects (d_av with 95% cluster-bootstrap CI, filled = supported) per method and compression level: three face-core traces and two ring controls.](figures/compression50/temporal_key_effects.png)

What the numbers look like in one clip: for a single matched clip (chosen by a fixed rule, not for its effect size: the first target id with usable fakes for all four methods, 035, and its middle clip), the figure below maps where the change happens. The real face's fine Cr texture changes little from frame to frame (core 0.91); all four fakes flicker inside the face (1.63-1.71), for Face2Face most visibly along the blended face contour. After motion compensation Deepfakes and FaceSwap change more than the real video around eyes and mouth (1.38, 1.84 vs 1.21) and Face2Face less (0.96), while the ring around the face is nearly the same in all five videos (0.66-0.80). One clip is an illustration, not evidence; the tables above are.

![One matched clip (target 035, frames 185-192, one crop window for all rows), real and the four fakes. Left: middle frame; centre: mean over the clip of the change of the Cr high-pass residual |HP_Cr(t) - HP_Cr(t-1)|; right: mean residual |Y(t) - warp(Y(t-1))| after Farneback motion compensation. Colour scales shared within a column; dashed square: face core, dotted squares: control ring; values below each map: clip features in the core (and ring). Script: scripts/temporal_flicker_figure.py.](figures/main50/temporal_flicker.png)

Limitations: clips of 8 frames (0.27 s at 30 fps) and 8 clips per video; the frame types inside a clip (P / B, Section II.7) are not controlled at c23 / c40, although real and fake were encoded by the same pipeline at identical frame indices; optical flow on 224 x 224 crops is coarse for small motions; and the clip-level AUCs, like those of Section II.13, measure information in this subset of FF++ under identity-disjoint cross-validation, not the performance of a deployable detector.

Answer to the temporal question: yes - consecutive frames reveal manipulation traces that single-frame analysis misses. Fine chrominance texture flickers in the faces of all four methods, which is the first trace shared by every method in this study; Deepfakes and FaceSwap also flicker in brightness and colour, whereas Face2Face and NeuralTextures are temporally too smooth. These traces are much stronger than the single-frame ones in uncompressed video (d_av up to 2.6, clip AUC 0.98-0.99), survive moderate compression for Deepfakes and FaceSwap, and largely vanish at c40.
