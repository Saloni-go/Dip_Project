# Classical Digital Image Processing for Analysing Facial Deepfake Artifacts
Final report - Part I: pilot study (10 FaceForensics++ target videos); Part II: main study (50 target videos) with compression study (c0 / c23 / c40)
CS7.404 Digital Image Processing
Saloni Goyal (2023115001), Nilanjana De (2023115002), Shravani K (2023115009)
8 November 2026, updated 2 December 2026 - code: github.com/Saloni-go/Dip_Project

## Summary of findings

We asked which measurable low-level properties of individual video frames differ between real and manipulated FaceForensics++ faces. Four classical analysis branches - Haar wavelet sub-bands (Marini et al.), multi-scale Laplacian/gradient structure (classical part of MLPN, Zhang et al.), spectral-correlation resampling traces with a contrario false-alarm control (Li et al.) and luminance/chrominance high-pass residuals (Talib et al.) - were applied to matched face crops. Cross-validated models measure the information these explicitly defined statistics carry together. Part I describes the exploratory pilot on 10 target videos. Part II expands the same pipeline to 50 targets (25 official split pairs, including the pilot) at c0, c23 and c40.

- The median within-video ICC of real-vs-fake frame differences is 0.53-0.66, with a design effect of about 18-22. The single-feature analysis uses video pairs as the unit, with exact sign flips through 16 pairs and Monte Carlo sign flips above 16 pairs, cluster-bootstrap intervals, and Benjamini-Hochberg and Benjamini-Yekutieli correction.
- With 32-50 video pairs per method, 1,771 of 4,536 c0 tests show supported real-vs-fake differences and 1,462 survive the dependence-robust Benjamini-Yekutieli correction (none did in the pilot). In the expanded sample 93% of the pilot findings remained supported and 98% kept the same direction. Because features within a family are correlated, these counts correspond to about 400 independent dimensions (effective number of tests) or 540-750 groups of strongly correlated features (Section II.15).
- The differences are consistent but small: median |d_av| 0.13 among supported features (13% of the between-video standard deviation), mostly with substantial overlap of real and fake distributions. They are measurable traces, not features that separate individual frames.
- Useful for classification? Individually, no: the best single features reach an AUC of about 0.7 for telling a fake frame from a real one, and most supported features 0.5-0.55; yet within matched pairs the same features separate a fake from its own original in most cases (Section II.11). Normalised Wasserstein distances (II.8), colour-histogram distances against a real-vs-real baseline (II.9) and the locations of the resampling detections (II.10) give the same picture.
- Combined, they are informative (Section II.13): logistic regression on all four families separates real from fake frames of unseen videos with AUC 0.75-0.94 at c0 (boosting 0.72-0.96), against 0.60-0.69 for the best single feature and a permutation null of about 0.5 - identities kept apart by cross-validating over whole split pairs. Chrominance-residual and multi-scale spatial statistics carry most of this; wavelet and resampling features are largely redundant given them. Under compression the joint information shrinks (0.59-0.72 at c40) and changes form (Section II.18).
- A stricter protocol confirms this (Section II.17): repeated grouped cross-validation, every choice made inside the training folds, and a permutation null that reruns the whole procedure. The four families reach video AUC 0.76-0.90 (LR) and 0.72-0.97 (boosting). The best single feature, chosen in-fold, reaches 0.58-0.70, and the null's 95th percentile is 0.57-0.61. Chrominance residuals carry the information no other family replaces (multi-scale spatial structure for Deepfakes). Wavelet features are redundant given them, and resampling features add almost nothing. The traces are method-specific (cross-method transfer 0.46-0.72), but one model trained on all four methods comes within 0.01-0.07 of each method's own model.
- The same protocol across compression levels (Section II.18):
  - The four-family frame AUC falls from 0.74-0.88 at c0 to 0.57-0.71 at c40. The gain over the best single feature drops from 0.10-0.21 to 0.01-0.07 for every method except Deepfakes (+0.14).
  - Transfer between levels is asymmetric. A c0 model applied at c40 loses only 0.01-0.07 against c40's own model, whereas a c40 model applied at c0 loses 0.13-0.31. A model trained on all levels pooled matches the level-specific models at c23 and c40.
  - Multi-scale spatial evidence keeps its predictive contribution under compression. Chrominance evidence loses most of it, except for NeuralTextures and Deepfakes, and resampling evidence loses it by c23. Retention of the single-feature statistics (II.6) and of predictive value agree in 10-11 of 16 method x family cells (rank correlation 0.46-0.69).
- For the real-versus-any-fake task, the all-family single-frame model with H.264 grid suppression reached AUC 0.774, 0.636 and 0.619 at c0, c23 and c40, respectively. Colour alone reached 0.808 at c0. The results identify useful cues in the study sample and quantify the loss of separation under heavy compression.
- Consecutive frames reveal what single frames miss (Section II.16): in clips of 8 consecutive frames the fine chrominance texture of the face flickers for all four methods (d_av 1.9-2.5 at c0) - the only trace shared by every method - and Deepfakes and FaceSwap also flicker in brightness or colour while Face2Face and NeuralTextures are temporally too smooth. A ring around the face shows no such change, so the trace is confined to the manipulated face. Temporal features separate fake from real clips of unseen identities with AUC 0.98-0.99 at c0 (clip means of the same statistics: 0.68-0.84); the chroma flicker is removed by c23, the Deepfakes brightness flicker survives to c40.
- Ten official FF++ split pairs outside the main study confirmed the compression effect for Deepfakes brightness flicker (Section II.20). The fake-minus-original gap fell 78% from c23 to c40, and it remained positive in nine pairs at c40. In a separate single-input scoring check on these videos, brightness flicker gave video AUC 0.825 versus 0.773 for the static model. The interval for the AUC gain includes zero.
- A second dataset confirms the single-feature findings but not the models (Section II.19): on Google/Jigsaw DeepFakeDetection (other actors, cameras and generator; 49 pairs at c23 / c40, analysed with the same pipeline after matching every fake frame to its original moment), 98% of the features that separate FF++ Deepfakes from real at c23 change in the same direction and 92% are also supported, and again the fake faces have fewer extreme fine-detail wavelet coefficients. Models trained on FF++ reach only AUC 0.51-0.58 on DFD (DFD's own cross-fitted model: 0.62), and vice versa, although they still score the fake above its own original in about three quarters of matched DFD frames: the direction of the change is shared, the baseline level of the statistics is dataset-specific. On consecutive frames (c23 / c40) the flicker of FF++ Deepfakes and FaceSwap does not recur - DFD's fakes are instead temporally and spatially too smooth - but clip models transfer better than frame models (FF++ Deepfakes to DFD: AUC 0.70; DFD to FF++ Deepfakes: 0.84).
- In single frames no feature differs consistently for all four methods; artifacts are method-specific. Face2Face changes multi-scale spatial structure most (362 features); NeuralTextures changes every family and is the only method flagged by the resampling detector (47% of crops vs 8% of real crops); FaceSwap leaves almost nothing in the spatial features and only diagonal (HH) wavelet traces; Deepfakes shows modest wavelet, colour and spatial changes.
- Compression: wavelet, spatial and colour traces of Deepfakes, Face2Face and NeuralTextures largely persist to c40 (1,235 supported features at c40 vs 1,771 at c0); FaceSwap's traces vanish by c23; the resampling signal is lost at c23 and the detector becomes unspecific at c40. A fix that also suppresses the H.264 macroblock grid (Section II.14) shows that these unspecific detections, and most resampling detections on real, Deepfakes, Face2Face and FaceSwap crops, were codec traces: with it the detector's false-alarm rate is 1-2% at every level (previously 8-33%) while NeuralTextures at c0 is still detected in 43% of crops. (The pilot had suggested that most signals vanish at c40 - with 10 videos that was a power limitation.)
- Real-data properties of FF++ that any frame-level analysis must handle: fakes can be narrower and longer than their originals; c0 videos carry block-coding traces of their compressed YouTube sources; frame types differ completely between c0 and c23/c40.
- In a six-split-pair re-encoding pilot at fixed H.264 QP 35 (Section II.21), forcing intra coding produced more Cr feature drift than inter-frame coding in every split pair. This result describes the two tested encodes and complements the frame-type analysis of the distributed FF++ files.
- A held-out registration audit recovered unique common-width and time mappings for 34 of 36 excluded pairs at c23 and 30 at c40. Four c0 prefixes also passed. The published feature estimates still describe the original 164 pairs, and the audit does not estimate their selection bias (Section II.22).

## I. Pilot study: 10 FaceForensics++ target videos

### I.1 Pilot summary (as written after the pilot)

We asked which measurable low-level properties of individual video frames differ between real and manipulated FaceForensics++ (FF++) faces, using classical image processing only (no learned features, no classifier). Four analysis branches, each based on a published method, were implemented and run on a pilot of 10 FF++ target videos (the first 10 entries of the official file list), their manipulated versions by Deepfakes, Face2Face, FaceSwap and NeuralTextures, and all three compression levels. A larger run with 50 target videos is in progress and will be reported in part 2; this pilot is exploratory.

- Frames of one video are strongly correlated (median intra-class correlation of real-vs-fake differences 0.53, design effect about 18). Treating frames as independent would declare 3,384 of 4,536 c0 tests significant; at the correct unit (video pairs) 1,299 have raw p < 0.05 and 467 survive Benjamini-Hochberg correction with a bootstrap interval excluding zero. None survives the dependence-robust Benjamini-Yekutieli correction - with 7-10 video pairs every result below is a lead, not a conclusion.
- Differences are method-specific. No feature differed for all four methods. Face2Face changed many wavelet (99) and spatial (212) features; NeuralTextures changed wavelet features (135, three of them strong); Deepfakes and FaceSwap showed almost nothing in these families; colour statistics showed nothing for any method.
- The clearest single signal is the resampling detector of Li et al. on NeuralTextures at c0: 78% of NeuralTextures crops were flagged as resampled against 6% of real crops, in the same direction for all 7 video pairs (overlap of real and fake distributions 31%).
- Compression removes most signals. From c0 to c23 the wavelet and spatial signals of Face2Face and NeuralTextures largely survive, the resampling signal does not; at c40 only NeuralTextures wavelet features remain, and the resampling detector flags 68% of real crops.
- Running on real data exposed four properties of FF++ that a careful analysis must handle: manipulated videos can differ in width and length from their originals, FF++ "lossless" c0 videos carry block-coding traces of their YouTube sources, and frame-type structure differs strongly between c0 and c23/c40.

## I.2 Data and experimental design

### I.2.1 Dataset and download

FF++ was obtained through the official access procedure and download script (EU2 server). The pilot uses the first 10 entries of the official filelist.json (5 split pairs; target ids 585, 599, 469, 481, 183, 253, 672, 720, 866, 878) for the originals and all four methods, at c0 (raw), c23 and c40: 150 videos, 6.2 GB. Every file was verified against the server's size (byte-exact), fully decoded, and checked for missing, duplicate or partial files - all 150 passed.

| Property (c0) | Value |
|---|---|
| Videos | 50 (10 originals + 4 x 10 manipulated) |
| Frames | 23,330 (359-736 per video), all decodable |
| Frame rate | 30 fps |
| Resolutions | 1280x720 (35), 1920x1080 (5), 854x480 (3), 656x480 (3), 832x480 (2), 640x480 (2) |
| Codec | H.264, lossless (c0); CRF 23 (c23), CRF 40 (c40) |

### I.2.2 Pairing of real and manipulated videos

FF++ names a manipulated video <target>_<source>: the target video provides background, pose and timing, the source provides identity (Deepfakes, FaceSwap) or expressions (Face2Face, NeuralTextures). The pixel-aligned real counterpart of a fake is therefore the original target video, and frame i of the fake should show the same moment as frame i of the original. On real data this was not always true, so it was checked rather than assumed:

- Resolution: Face2Face and NeuralTextures crop the width to a multiple of 16 (854 to 832 px for target 469, 656 to 640 px for 720). These 4 pairs cannot be compared pixel by pixel and were excluded.
- Length: a fake often has the length of its source video, and Face2Face fakes can be longer than their target. An alignment check compared fake frame i with original frames i-3...i+3 (PSNR, grey, downscaled). 34 of 36 checked pairs are aligned at offset 0 (median PSNR at offset 0: 37.0 dB), including 12 of the 14 pairs with different lengths - the extra frames are only at the end. Two pairs (Face2Face and NeuralTextures of target 253) were ambiguous and excluded.

Result: 34 of 40 pairs usable at every compression level (Deepfakes 10, FaceSwap 10, Face2Face 7, NeuralTextures 7). Excluded pairs are listed in the validation report and never silently dropped.

### I.2.3 Frame sampling and face preprocessing

From each target, 32 frames were sampled uniformly over the frame range common to the original and all its usable fakes; the original and every fake use identical frame indices (1,408 crops at c0). Faces were detected with MTCNN (facenet-pytorch, CPU) on the original frame, the box was enlarged 1.3x, made square and resized to 224 x 224 (the preprocessing of Marini et al.). The same crop window was applied to every manipulated frame, so real and fake crops are spatially aligned. For the compression study, the c0 crop windows were reused at c23 and c40 (identical crops at all levels).

| Face preprocessing (c0) | Value |
|---|---|
| Crops with a detected face | 1,408 / 1,408 |
| MTCNN confidence | median 0.99994, minimum 0.988 |
| Enlargement | exactly 1.3x on every crop; 90 windows shifted to stay inside the frame |
| Crop side before resize | 254-535 px (median 348) |
| Real/fake pairs with both crops | 1,088 / 1,088 |
| Fake's own detection vs. real window | IoU median 0.93, none below 0.5 |

![Sampled pilot frames: full frame with face box (green), 1.3x square (yellow) and crop window (red); then the 224 x 224 crops of the original and the four manipulations. Columns marked "not in manifest" are excluded pairs.](figures/pilot/crop_samples.jpg)

## I.3 Methods

All features are explicitly defined statistics (mean, variance, energy, percentiles, kurtosis, histogram entropy, ...) computed per crop; full definitions are in docs/ of the repository.

### I.3.1 Frequency domain: Haar wavelets (Marini et al., 2026)

One-level 2-D Haar DWT of each RGB channel of the 224 x 224 crop (12 sub-bands LL, LH, HL, HH of 112 x 112). Per sub-band: mean, variance, energy, relative energy, absolute mean, skew, kurtosis, percentiles, near-zero fraction and histogram entropy - 246 features. The paper's ResNet-50 is not used.

### I.3.2 Spatial domain: Laplacian pyramid and gradients (Zhang et al., 2025, MLPN)

Five-level Laplacian pyramid of the luma channel (residuals at 224, 112, 56, 28 and 14 px), Sobel gradient magnitude and orientation statistics and the Laplacian operator response at every level - 479 features. Only these classical components of MLPN are used; no XceptionNet, no localisation network.

### I.3.3 Resampling traces: spectral correlation with false-alarm control (Li et al., 2025)

Content suppression, 2-D DFT, Pearson correlation of non-overlapping spectral patches at every distance d, counting of local correlation maxima, binomial Number of False Alarms (NFA), suppression of JPEG/block distances kN/8 and bidirectional cross-validation, implemented from the paper (parameters it does not state taken from the authors' code). It is applied to the native-resolution crop window, because the 224 resize is itself a resampling. Features: minimum log10 NFA, most significant distance, peak shares, and decisions at epsilon = 1 - 17 features.

### I.3.4 Colour: luminance and chrominance residuals (Talib et al., 2025)

OpenCV YCbCr, LAB and HSV; luminance {Y, L, V} and chrominance {Cb, Cr, a, b, H, S} (plus RGB) and their high-pass residuals with the paper's kernel [[0,-1,0],[-1,4,-1],[0,-1,0]] - 392 features. The paper's DenseNet models are not used.

### I.3.5 Statistics

Each manipulated video is paired with its original, and frames are matched by index, so the independent unit is the video pair, not the frame. For every feature, method and compression level the per-video mean difference D (fake - real) is tested with an exact sign-flip permutation test (exchangeability of real/fake within a pair); the effect size is d_av = mean D / between-video SD, with cluster (video) bootstrap 95% intervals. Benjamini-Hochberg FDR is applied within each feature family x method x level; Benjamini-Yekutieli (arbitrary dependence) and Holm are reported as stricter checks. A feature is "supported" if BH q < 0.05, its bootstrap interval excludes 0 and at least 5 videos are available. Overlap (overlap coefficient, paired AUC) is reported because a statistically supported shift with heavy overlap does not separate individual frames. The smallest possible p-value with n video pairs is 2/2^n (0.002 for 10 pairs, 0.016 for 7).

## I.4 Results (c0)

### I.4.1 Frames are not independent observations

| Test level (c0, 4,536 tests) | p < 0.05 or supported |
|---|---|
| Frame-level Wilcoxon, frames treated as independent (naive) | 3,384 |
| Video-level sign-flip test, raw p | 1,299 |
| Supported (BH q < 0.05 + bootstrap CI excludes 0) | 467 |
| Benjamini-Yekutieli q < 0.05 | 0 |

The median intra-class correlation of the frame differences is 0.53 and the median design effect 17.5: 32 frames of a video carry roughly the information of two independent observations. The naive frame-level analysis overstates the evidence by more than an order of magnitude.

![Clustered (video-level) versus naive (frame-level) p-values at c0. Points far below the diagonal are features that only look significant when correlated frames are counted as independent.](figures/pilot/clustering_c0.png)

### I.4.2 Overview by family and method

Number of features with a supported real-vs-fake difference at c0 (video pairs: Deepfakes 10, Face2Face 7, FaceSwap 10, NeuralTextures 7):

| Family (features) | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|
| Wavelet (246) | 0 | 99 | 0 | 135 (3 strong, 32 moderate) |
| Spatial (479) | 0 | 212 | 0 | 0 |
| Resampling (17) | 0 | 0 | 8 (moderate) | 13 (strong) |
| Colour (392) | 0 | 0 | 0 | 0 |

Effect sizes relative to the between-video spread are mostly small (median |d_av| 0.03-0.21 per family and method): scenes differ far more from each other than a fake differs from its original. Supported features are therefore usually consistent but small shifts (large paired d_z, small d_av).

![Distribution of |d_av| over all features of each family, per method (c0): most real-vs-fake shifts are small relative to the differences between videos.](figures/pilot/effect_by_family_c0.png)

### I.4.3 Wavelet sub-bands

The strongest wavelet differences are for NeuralTextures in the diagonal detail band: the share of detail energy in HH drops for the fake (G channel: d_av = -1.13, 95% CI [-2.96, -0.79], all 7 videos, p = 0.016; B channel d_av = -0.97), i.e. NeuralTextures faces are smoother at the finest diagonal scale. Face2Face shifts the lower tail of the horizontal-detail coefficients (LH 1st percentile, d_z about 3, d_av about 0.3) - consistent but small relative to scene variation. Supported Face2Face/NeuralTextures features span all bands (HH 71, LH 69, HL 58, LL 36).

![Haar sub-bands of a matched real/NeuralTextures pair: crops and |fake - real|, then per channel LL and the detail bands for real and fake and their |fake| - |real| difference (blue = weaker in the fake).](figures/pilot/subbands_NeuralTextures.jpg)

### I.4.4 Laplacian pyramid and gradients

All 212 supported spatial features belong to Face2Face, spread over every pyramid level and all four map types (Gaussian levels, Laplacian residuals, gradient magnitude, Laplacian response). The effects are small (|d_av| at most 0.43) but consistent across the 7 videos. For NeuralTextures the fine-scale Laplacian response energy drops consistently (d_z = -4.4) but misses the FDR threshold (q = 0.058) - a candidate for the 50-video run.

![Paired effect size of residual / gradient energy across pyramid scales (0 = finest) for each method.](figures/pilot/scale_profile.png)

### I.4.5 Resampling traces

First run (finding). With the paper's setting for uncompressed images (rank transform, no JPEG handling), 96.6% of real crops were called resampled, and for 99.1% of them the most significant distance satisfied d/N = k/8 (chance level about 16%). These are 8 x 8 block-coding peaks: FF++ c0 videos are lossless re-encodes of YouTube videos that were already lossily compressed. The paper's setting for compressed images (TV residual, suppression of the kN/8 distances) was therefore used at every level; it removed the block peaks (1.9% of detections at k/8).

| Crops called resampled (c0) | Real | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|---|
| epsilon = 1 (a contrario default) | 5.9% | 1.6% | 1.8% | 1.9% | 78.1% |
| authors' threshold (uncalibrated for faces) | 0% | 0% | 0% | 0% | 46.4% |

NeuralTextures is the only method the detector picks out: the minimum log10 NFA falls from 0.82 (real) to -13.9 (fake), in the same direction for all 7 pairs (d_av = -1.39, CI [-6.5, -1.1], p = 0.016, q = 0.020), with an overlap coefficient of 0.31 and the fake lower in 89% of matched frames. This fits how NeuralTextures works - the face region is re-rendered and resized back into the frame. For FaceSwap the fakes are slightly less "resampled" than the real crops (moderate, d_av = 0.87). The positive control (the 224 crops, resized from about 348 px with area interpolation) detected the expected distance in only about one third of crops; strongly anti-aliased downscaling is hard for this method, as the paper also reports.

![Resampling detection rates (Wilson 95% intervals) for the native crops and the 224-crop positive control.](figures/pilot/detection_rates.png)

![Matched real / NeuralTextures pair: native crop, TV residual, spectrum, and log10 NFA(d) along both axes and after cross-validation. Dashed: epsilon = 1.](figures/pilot/resampling_example_NeuralTextures.jpg)

### I.4.6 Colour channels and residuals

No colour feature is supported for any method. Some chrominance residual statistics move consistently in single methods (FaceSwap Cr residual energy: fake higher in 99% of matched frames, d_av = 0.99, raw p = 0.002) but do not survive correction within the 392-feature colour family. Luminance and chrominance were analysed as separate families; neither shows supported effects at c0.

![Real-vs-fake effect size (median and maximum |d_z|) for luminance, chrominance and RGB, raw channels and high-pass residuals.](figures/pilot/luma_vs_chroma.png)

### I.4.7 Common versus method-specific artifacts

| Family (c0) | common to all 4 | shared by 2-3 | specific to 1 | opposite signs | none |
|---|---|---|---|---|---|
| Wavelet | 0 | 78 | 74 | 2 | 92 |
| Spatial | 0 | 0 | 212 | 0 | 267 |
| Resampling | 0 | 0 | 5 | 8 | 4 |
| Colour | 0 | 0 | 0 | 0 | 392 |

No feature differs consistently for all four methods. Effect-size profiles of Deepfakes, Face2Face and FaceSwap resemble each other in the resampling family (Spearman 0.76-0.96) while NeuralTextures runs in the opposite direction (-0.63 to -0.68). Direct method-vs-method tests on the same target videos find 219 wavelet, 47 spatial, 41 resampling and 116 colour features that differ between some pair of methods (BH q < 0.05 within family and pair).

## I.5 Compression (c0 vs c23 vs c40, same 10 targets, identical crops)

The compression study re-ran the full pipeline on the c23 and c40 copies with one configuration: identical frame indices, identical crop windows (detected at c0) and identical feature definitions at every level. All experimental controls passed.

| Supported features | c0 | c23 | c40 |
|---|---|---|---|
| Wavelet - Face2Face | 99 | 84 | 0 |
| Wavelet - NeuralTextures | 135 | 131 | 93 |
| Spatial - Face2Face | 212 | 200 | 0 |
| Resampling - FaceSwap | 8 | 0 | 0 |
| Resampling - NeuralTextures | 13 | 0 | 0 |
| Colour, Deepfakes, others | 0 | 0 | 0 |

| Crops called resampled (epsilon = 1) | c0 | c23 | c40 |
|---|---|---|---|
| Real | 5.9% | 10.6% | 68.4% |
| NeuralTextures | 78.1% | 20.5% | 79.0% |
| Deepfakes / Face2Face / FaceSwap | 1.6-1.9% | 8.5-10.9% | 70.0-75.0% |

- Wavelet and spatial signals of Face2Face and NeuralTextures largely survive c23 (stable and retained: spatial Face2Face 193 of 212, wavelet NeuralTextures 129 of 135); at c40 only NeuralTextures wavelet features keep a signal (12 stable, 66 retained but changed).
- The resampling signal is lost at c23, and at c40 compression traces dominate: real crops are flagged as often as fakes, so the detector no longer separates them.
- What compression does to the features themselves (real frames, Lin's concordance with c0): spatial 1.00 / 0.99 (c23 / c40), colour 0.99 / 0.88, wavelet 1.00 / 0.75, resampling 0.21 / 0.04. Spatial statistics are almost unchanged even at c40; resampling statistics are rewritten by the codec.

![Retention of the real-vs-fake effect of wavelet features: d_av at c0 versus c23 and c40 per method (diagonal = unchanged).](figures/pilot/retention_wavelet.png)

![Stability classes of the wavelet features under compression per method and level.](figures/pilot/stability_wavelet.png)

### I.5.1 Video decoding and frame sampling

- Index-to-time conversion is exact (maximum error 0.3 microseconds) and ffprobe and OpenCV agree on every frame count.
- Frame types differ completely between levels: c0 is 0.7% I-frames and 99.3% P-frames; c23 and c40 are 0.7% I, 25.1% P and 74.2% B-frames. An I-frame-only analysis would have about one frame per video and was not pursued; no frame-type dependence of compression changes was detected (0 of 11,340 tests), but this test has little power with so few I-frames.
- 98.3% of sampled frames are identical moments in the c0 and c23/c40 copies (best match at offset 0; median PSNR to c0 43.8 dB at c23, 33.8 dB at c40); 1.7% best match a neighbouring frame, possibly near-static scenes.

![Share of I, P and B frames among the sampled frames per compression level and category.](figures/pilot/frame_types.png)

## I.6 Problems found on real data and how they were handled

- Pair geometry and timing (Section I.2.2): resolution check plus a PSNR-based temporal alignment check; 6 of 40 pairs excluded and listed.
- Block-coding traces in c0 (Section I.4.5): switched the resampling branch to the paper's compressed-image setting at every level and documented the decision.
- Compute environment (IIIT ADA cluster): compute nodes cannot see the /share1 storage, so every job stages its study's data and outputs to node-local scratch and writes results back. An early version copied all studies back and overwrote newer pilot results; it was fixed to stage only the job's own study and never overwrite newer files, and the affected pilot steps were re-run.
- One cluster node with full scratch disks was excluded; one JSON bug in the decoding summary was fixed. 104 automated tests (synthetic videos) pass.


## II. Main study: 50 FaceForensics++ target videos

Part II repeats the identical pipeline (same code, same settings, same statistics; only the list of ids changes) on the first 50 entries of the official FF++ file list - 25 split pairs, a superset of the 10 pilot ids - at c0 (main study) and at c0 / c23 / c40 (compression study).

### II.1 Data, pairing and preprocessing

| Item (c0) | Pilot (Part I) | Main study |
|---|---|---|
| Videos downloaded and verified (byte-exact, decodable) | 50 | 250 (750 with c23/c40, 22 GB) |
| Frames in the videos | 23,330 | 117,277 (287-1,496 per video) |
| Resolutions | 6 | 12 (576x480 ... 1920x1080) |
| Real/fake pairs usable / expected | 34 / 40 | 164 / 200 |
| - excluded: width cropped to a multiple of 16 (Face2Face, NeuralTextures) | 4 | 32 |
| - excluded: temporal alignment ambiguous | 2 | 4 |
| Pairs of different length that align at offset 0 | 12 / 14 | 69 / 72 |
| Video pairs per method (DF / F2F / FS / NT) | 10 / 7 / 10 / 7 | 50 / 32 / 50 / 32 |
| Sampled face crops (32 frames per target) | 1,408 | 6,848 |
| Faces detected | 1,408 / 1,408 | 6,848 / 6,848 (min confidence 0.970) |
| Real/fake crop pairs | 1,088 | 5,248 |

The resolution and length properties found in the pilot recur at the larger scale: every Face2Face / NeuralTextures video whose original width is not a multiple of 16 is narrower than its original and was excluded; fakes of different length are aligned at offset 0 with the extra frames at the end. 155 crop windows had to be shrunk because the 1.3x box exceeded the frame (close-up videos); they are flagged in the face index. All experimental controls (consistent ids, identical frame indices, one preprocessing configuration, equal resolutions, one feature definition per branch) passed.

### II.2 Sampling structure

| Test level (c0, 4,536 tests) | Pilot | Main study |
|---|---|---|
| Frame-level Wilcoxon, frames as independent (naive) | 3,384 | 3,774 |
| Video-level sign-flip test, raw p < 0.05 | 1,299 | 2,123 |
| Supported (BH q < 0.05 + bootstrap CI excludes 0) | 467 | 1,771 |
| Benjamini-Yekutieli q < 0.05 (arbitrary dependence) | 0 | 1,462 |
| Holm (family-wise) < 0.05 | 0 | 1,172 |
| Median ICC of frame differences / design effect | 0.53 / 17.5 | 0.66 / 21.5 |

With 32-50 video pairs per method the tests have real power: 1,462 differences survive the dependence-robust correction that rejected everything in the pilot. Frames remain strongly clustered (32 frames of a video carry the information of about 1.5 independent observations), so the video-level design is still essential.

![Clustered (video-level) versus naive (frame-level) p-values, main study (c0).](figures/main50/clustering_c0.png)

### II.3 Results by family and method (c0)

The tables in this section preserve the original N/8-grid comparison. After N/16 suppression, supported resampling features for Deepfakes, Face2Face, FaceSwap and NeuralTextures are 5, 0, 4 and 13, respectively. NeuralTextures remains the only method with a clear c0 excess of resampling calls (42.8% of native crops versus 1.5% on originals). Section II.14 gives the corrected results.

| Supported features (BY-robust) | Deepfakes (50) | Face2Face (32) | FaceSwap (50) | NeuralTextures (32) |
|---|---|---|---|---|
| Wavelet (246) | 128 (109) | 154 (133) | 55 (18) | 177 (166) |
| Spatial (479) | 71 (57) | 362 (311) | 1 (0) | 221 (191) |
| Resampling (17) | 10 (9) | 14 (11) | 14 (12) | 13 (13) |
| Colour (392) | 112 (98) | 172 (139) | 66 (34) | 201 (161) |

Every family now shows supported differences for every method except spatial features for FaceSwap. The differences are, however, small and the distributions overlap: among the 1,771 supported features the median |d_av| is 0.13 (shift of 13% of the between-video standard deviation), 1,485 have substantial overlap, and only 7 reach the "strong" class (all NeuralTextures). They are consistent paired shifts, not separable distributions.

- Wavelet: FaceSwap changes almost only the diagonal band HH (42 of 55 supported; e.g. maximum |HH| coefficient, d_av = 0.39). NeuralTextures makes HH sparser (share of near-zero B-HH coefficients higher in 100% of matched frames, d_z = 3.6, d_av = 0.57). Face2Face changes all bands, most in LH (51).
- Spatial: Face2Face changes every pyramid level and map type (362 features; e.g. median fine-scale Laplacian response, d_av = -0.53); NeuralTextures mainly the Gaussian levels and gradients (strongest: 1st percentile of fine-scale gradient magnitude, d_av = 0.75); FaceSwap leaves the multi-scale structure untouched.
- Colour: chrominance residuals carry the largest colour effects - Cr residual kurtosis for Face2Face (d_av = 0.72) and FaceSwap (0.59), hue residual for NeuralTextures (d_av = -0.82, strong). Caution: the hue residual follows the original method's linear high-pass filter, which ignores that hue is an angle that wraps around at red - where skin tones lie - so this value may partly reflect wrap-around artefacts; no conclusion in this report rests on it. NeuralTextures changes chrominance most (79 chroma, 57 luma features), FaceSwap mostly chrominance (41 vs 14).
- Resampling: the NeuralTextures signal of the pilot is confirmed (table below); for the other methods the fakes look slightly less resampled than the real crops (tiny effects, |d_av| <= 0.35).

| Crops called resampled (c0) | Real | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|---|
| Pilot, epsilon = 1 | 5.9% | 1.6% | 1.8% | 1.9% | 78.1% |
| Main study, epsilon = 1 | 8.4% | 6.1% | 5.4% | 4.1% | 46.9% |
| Main study, authors' threshold | 2.8% | 1.8% | 0.5% | 0.3% | 30.7% |

For NeuralTextures the minimum log10 NFA drops from -0.05 (real) to -9.4 (fake): d_av = -0.78, 95% CI [-1.08, -0.58], BY q = 0.0007, 32 video pairs, overlap coefficient 0.65. Only 1.8% of detections fall on block-coding distances, confirming the compressed-image setting. The 224-crop positive control detected resampling in 38% of crops.

![|d_av| over all features of each family per method, main study (c0).](figures/main50/effect_by_family_c0.png)

![Resampling detection rates (Wilson 95% intervals), main study.](figures/main50/detection_rates.png)

<!-- pagebreak -->

### II.4 Pilot findings in the expanded study

| Pilot-supported features | Pilot | Supported again at 50 ids |
|---|---|---|
| Wavelet - Face2Face | 99 | 81 |
| Wavelet - NeuralTextures | 135 | 135 |
| Spatial - Face2Face | 212 | 195 |
| Resampling - FaceSwap | 8 | 8 |
| Resampling - NeuralTextures | 13 | 13 |
| All | 467 | 432 (93%; 457 = 98% with the same direction) |

The pilot's effect sizes agree with those from the expanded sample (Spearman correlation of d_av over features: wavelet 0.88, spatial 0.84, resampling 0.89, colour 0.75). The extra targets increased power to detect smaller Deepfakes and colour effects. The 50-target sample includes the 10 pilot targets. Section II.20 uses a separate held-out sample.

### II.5 Common versus method-specific artifacts

The counts below are from the original comparison. The grid-corrected resampling branch leaves zero supported Face2Face resampling features and retains the NeuralTextures effect. The other three feature families are unaffected by the grid change. Sections II.14 and II.15 give the corrected feature counts and account for redundancy.

| Family (c0) | common to all 4 | shared by 2-3 | specific to 1 | opposite signs | none |
|---|---|---|---|---|---|
| Wavelet | 0 | 111 | 35 | 59 | 41 |
| Spatial | 0 | 166 | 219 | 24 | 70 |
| Resampling | 0 | 2 | 1 | 12 | 2 |
| Colour | 0 | 139 | 110 | 41 | 102 |

Still no feature differs consistently for all four methods. Similarity of effect-size profiles: in resampling NeuralTextures is the opposite of the other three (Spearman -0.53 to -0.58, no supported feature with the same sign) while Deepfakes, Face2Face and FaceSwap agree (0.69-0.77, all signs equal); in wavelet and spatial features Deepfakes resembles NeuralTextures (0.81, 0.69); FaceSwap is the most distinct method overall. Direct method-vs-method tests on the same target videos find 699 wavelet, 762 spatial, 858 colour and 59 resampling features that differ between some pair of methods.

![Common, shared, method-specific and opposite-sign features per family, main study (c0).](figures/main50/pattern_counts.png)

### II.6 Compression: c0 versus c23 versus c40 (50 targets)

The original resampling counts below diagnose the codec confound. With the corrected N/16 rule (Section II.14), genuine c40 calls fall from 32.6% to 2.0%. The c23 and c40 rates are 1.2–2.1% across the manipulated groups, including NeuralTextures. The c0 NeuralTextures signature survives the correction.

The compression study re-ran the full pipeline on the c0, c23 and c40 copies of the same 50 targets with one configuration: identical frame indices, crop windows detected at c0 and reused at c23 / c40 (0 of 6,848 windows differ across levels), identical feature definitions. All controls passed, and the c0 results reproduce the main study exactly (same 1,771 supported features, Spearman correlation of effect sizes 1.0).

| Supported features | c0 | c23 | c40 |
|---|---|---|---|
| Wavelet - Deepfakes / Face2Face / FaceSwap / NeuralTextures | 128 / 154 / 55 / 177 | 113 / 138 / 8 / 165 | 86 / 89 / 0 / 138 |
| Spatial - Deepfakes / Face2Face / FaceSwap / NeuralTextures | 71 / 362 / 1 / 221 | 67 / 362 / 2 / 217 | 52 / 320 / 0 / 180 |
| Colour - Deepfakes / Face2Face / FaceSwap / NeuralTextures | 112 / 172 / 66 / 201 | 117 / 152 / 0 / 207 | 84 / 133 / 0 / 144 |
| Resampling - all methods | 51 | 3 | 9 |
| All (BY-robust) | 1,771 (1,462) | 1,551 (1,276) | 1,235 (962) |

| Crops called resampled (epsilon = 1) | c0 | c23 | c40 |
|---|---|---|---|
| Real | 8.4% | 9.8% | 32.6% |
| NeuralTextures | 46.9% | 15.7% | 42.3% |
| Deepfakes / Face2Face / FaceSwap | 4.1-6.1% | 8.6-10.2% | 33.1-41.5% |

What happens to each supported real-vs-fake difference (stability classes, all families and methods):

| Class | c23 | c40 |
|---|---|---|
| Stable and retained (feature itself stable, effect kept) | 1,328 | 485 |
| Retained but feature values changed by compression | 21 | 527 |
| Signal lost | 414 | 746 |
| Sign flipped | 8 | 13 |
| Emerges only after compression | 101 | 146 |

- Moderate compression (c23) keeps most traces: 1,349 of the differences are retained. Heavy compression (c40) keeps about half (1,012), but most of those survive with changed feature values.
- Method dependence: FaceSwap's traces are the most fragile (wavelet 55 to 8 to 0, colour 66 to 0 at c23); Face2Face's multi-scale spatial traces are the most robust (362 at c0 and c23, 320 at c40; 229 stable and retained at c40). NeuralTextures keeps wavelet, spatial and colour evidence through c40.
- Resampling: the NeuralTextures signature falls to the real level at c23 (15.7% vs 9.8%); at c40 the codec dominates and about a third of all crops, real or fake, are flagged.
- What compression does to the features themselves (Lin's concordance of real-frame values with c0): spatial 1.00 / 0.98 (c23 / c40), wavelet 0.99 / 0.76, colour 0.99 / 0.78, resampling 0.74 / 0.44. Multi-scale spatial statistics are nearly unaffected even at c40.
- Features that only become significant after compression ("emerges", 101 at c23 and 146 at c40) most likely reflect an interaction of the codec with the manipulated region and are not treated as manipulation traces.

![Retention of the real-vs-fake effect of wavelet features: d_av at c0 versus c23 and c40 per method (diagonal = unchanged).](figures/compression50/retention_wavelet.png)

![Stability classes of the spatial features under compression per method and level.](figures/compression50/stability_spatial.png)

![Feature stability (concordance of real-frame values with c0) versus retention of the real-vs-fake effect.](figures/compression50/ccc_vs_retention.png)

### II.7 Video decoding and frame types (50 targets)

- Sampling is exact at every level: index-to-time error below 1 microsecond and no frame-count disagreement between decoders (20,544 sampled frames).
- 97.4% of sampled frames show the same moment in the c0 and c23 / c40 copies (13,341 of 13,696 compared; the rest best match a neighbouring frame, typically in near-static scenes); median PSNR to c0: 43.3 dB at c23, 32.8 dB at c40.
- Frame types: c0 is 0.45% I-frames and 99.55% P-frames; c23 and c40 are 0.45% I, 32.4% P and 67.2% B-frames.
- Frame type matters under compression: for the sampled frames that are I-frames, compression changes the features less than for P/B-frames - in 3,019 of 3,112 significant comparisons (of 11,340) the change on I-frames was smaller, typically about half (median ratio 0.45). Uniform sampling gives predominantly P/B-frames. Section II.21 addresses the limited coverage of shared I-frames through a separate controlled re-encoding pilot.

![Share of I, P and B frames among the sampled frames per compression level and category.](figures/compression50/frame_types.png)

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

### II.18 Compression analysis with the repeated-CV combination framework (extends II.6 and II.13)

Section II.6 measured, feature by feature, how much of each real-vs-fake difference survives H.264 compression; Section II.13 combined the families within and across levels with a first evaluation framework. Here the stricter framework of Section II.17 (same models, folds and settings) is rerun on the compression study, to ask (1) how well the combined models do at each level separately, (2) whether a model trained at one level works at another, and (3) which families keep their predictive contribution as compression gets heavier, and whether that matches the statistical signal retention of II.6. Like II.13 and II.17, this goes beyond the project's original no-classifier scope; the models measure joint information, they are not proposed detectors.

Data. The existing compression-study features (no new extraction): 20,544 crops (c0 6,848, c23 6,848, c40 6,848; identical crops at every level, 0 crops missing at some level and dropped), 1,120 features (wavelet 243, spatial 479, colour 381, resampling 17) after the II.17 exclusions and 14 features constant over all levels. One feature set for all levels, so a model fitted at one level can score another. Resampling features: resampling.

Evaluation. 5-fold CV grouped by official split pair (25 groups), repeated with 5 seeds (the same fold assignment as II.17 for the same seed). A held-out split pair is held out at every level at once, so a model never sees any copy (c0, c23 or c40) of a test identity; the leakage audit between the training crops and the test crops of all levels was zero for every split. For each training level (c0, c23, c40, mixed; mixed = all levels pooled) every model is fitted once per fold and scores the held-out crops at every level: test level = training level gives the within-level result, any other test level the cross-compression transfer. Models: L2 logistic regression (LR, penalty by grouped inner CV over [0.001, 0.01, 0.1]) and gradient boosting (GBM, fixed settings), on each family alone, all four, and all four minus one family; best single feature chosen inside the training folds. Values: mean over seeds (+- SD); 95% intervals [in brackets] from 1000 cluster-bootstrap resamples of split pairs on the seed-averaged scores; label-permutation null (20 permutations per training level and task, video labels permuted within split pairs at the training level, full procedure rerun; the null models also score the other levels, which gives a null for transfer).

![Cross-compression design. Left: the test split pairs of a fold are held out at every level at once, so no copy of a test identity is seen in training. Right: each fit (training level c0, c23, c40 or all three pooled) scores the held-out pairs at every level; diagonal = within level, off-diagonal = transfer.](figures/compression50/compression_cv/design.png)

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

![The same at video level (mean crop score per video).](figures/compression50/compression_cv/auc_by_level_video_auc.png)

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

![The two contrasts in one view: (a) the gain of combining all four families over the best single feature shrinks towards zero at c23 / c40 except for Deepfakes; (b) a model trained at c40 loses most when applied at c0, a c0 model loses little at c40, and the pooled (mixed) model matches the level's own model at c40 but not at c0. Bars = 95% cluster-bootstrap intervals.](figures/compression50/compression_cv/key_contrasts.png)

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

**What compression does to the combined evidence.**

- **The joint information shrinks, and unevenly.** The four-family LR reaches a frame AUC of 0.74-0.88 at c0, 0.61-0.71 at c23 and 0.57-0.71 at c40. This agrees with II.13 (0.59-0.72 at c40) under the stricter protocol.
  - Deepfakes keeps most of it (0.77 / 0.71 / 0.71).
  - NeuralTextures loses most (0.88 / 0.66 / 0.62). Face2Face falls to 0.57 and FaceSwap to 0.59.
  - FaceSwap at c40 is no longer distinguishable from the permutation null (p = 0.19).
- **Combining stops paying off once the video is compressed.**
  - At c0, all four families beat the best single feature by 0.10-0.21 frame AUC, and every interval is above zero.
  - At c23 and c40 the gain is 0.01-0.07 for every task except Deepfakes (+0.12 / +0.14). The intervals for Face2Face, NeuralTextures and real vs any fake reach zero.
  - Whatever survives heavy compression is concentrated in a few features, so a single well-chosen statistic does nearly as well. For real vs any fake at c40, the best single feature reaches 0.60 and all four families 0.60.
- **Transfer between levels is asymmetric.**
  - A c0 model applied at c40 loses only 0.01-0.07 against c40's own model. The interval includes zero for Face2Face, FaceSwap and any fake; the loss is significant only for Deepfakes (0.07) and NeuralTextures (0.05).
  - A c40 model applied at c0 loses 0.13-0.31, and every interval is above zero. For real vs any fake it falls to chance (0.51).
  - So the low absolute c0 -> c40 numbers (0.55-0.66) mostly reflect how little c40 supports at all: the c0 model gets most of what is achievable there.
  - The reverse fails because a c40 model learns only the coarse traces that survive compression. At c0 these are outweighed by the fine-scale evidence it never saw, and II.6 found features whose direction changes or that only emerge under compression.
  - This refines the earlier statement (II.13) that c0 models "do not transfer" to c40.
- **Pooling levels is the practical answer.**
  - A model trained on c0, c23 and c40 together matches each level's own model at c23 and c40: differences -0.00 to +0.02, all intervals include zero.
  - It costs 0.02-0.09 at c0, with intervals above zero for Face2Face, FaceSwap, NeuralTextures and any fake.
  - So a model that does not know the compression level gives up only part of the c0 advantage.
- **Which families keep their contribution.**
  - **Spatial (multi-scale Laplacian and gradient structure)** is the robust family. Alone, it is the best family at c23 and c40 for every task except NeuralTextures at c23. For Deepfakes its leave-one-family-out drop is unchanged across levels (+0.066 / +0.068 / +0.064).
  - **Colour** is the fragile family. At c0 it contributes most for Face2Face, FaceSwap, NeuralTextures and any fake; NeuralTextures colour alone reaches 0.90 AUC. At c40 its leave-one-family-out drop is about zero or negative for Face2Face, FaceSwap and NeuralTextures (-0.013 / -0.019 / -0.007). Its permutation importance for Face2Face falls from 0.176 to 0.030.
    - This fits how H.264 treats colour: chroma is subsampled 4:2:0 and quantised at least as coarsely as luma, so fine Cb/Cr residual texture is the first to go.
    - Exceptions: NeuralTextures colour keeps a permutation importance of 0.12 at c40, and the Deepfakes colour drop rises to +0.039.
  - **Wavelet** declines gradually and keeps most for Deepfakes.
  - **Resampling** contributes only to NeuralTextures at c0 (alone 0.68, importance 0.034) and to nothing at c23 or c40. This matches the loss of the resampling signal in II.6 and II.14.
- **Statistical and predictive retention mostly agree.**
  - The two give the same verdict ("both kept" or "both lost") in 10 of 16 method x family cells at c23 and 11 of 16 at c40.
  - Across cells they rank-correlate positively: rho 0.55 (family alone) and 0.69 (permutation importance, LR) at c23; 0.46 and 0.61 at c40.
- **The disagreements are systematic.**
  - **"Statistics only"** (mainly Face2Face and NeuralTextures, spatial and colour): the differences stay supported with the same sign, but the family alone loses more than half of its above-chance AUC. The paired test removes between-video variation; an unpaired classifier must overcome it. A shift can therefore remain detectable within pairs after it has become too small to separate unrelated videos.
  - **"Predictive only"** (FaceSwap: wavelet, spatial, colour): II.6 finds almost no FaceSwap differences left at c23 / c40, yet the wavelet and spatial families alone keep 53-84% of their c0 AUC excess. The remaining signal is spread over many features, each below the per-feature threshold.
- **What makes a family useful.** Its strongest feature (|AUC - 0.5| of the best feature) predicts how well the family does alone at every level (rho 0.70-0.85). The number of supported features predicts it only moderately (0.41-0.65), and their typical effect size (median |d_av|) does not (-0.14 to 0.39).

**Answer to the compression question.** Under compression the multi-scale spatial evidence keeps its predictive contribution for all methods. Wavelet evidence partly keeps it. Colour evidence keeps it only for NeuralTextures and Deepfakes, and resampling evidence loses it already at c23. The statistical retention of II.6 predicts this ordering. Per family, however, it overstates what survives for Face2Face and NeuralTextures and understates it for FaceSwap.

**Caveats.**
- All levels share the same 25 split pairs, so the transfer contrasts are paired but carry intervals of about +-0.04.
- With 20 permutations, p cannot fall below 0.048.
- The resampling features are the original ones. The run with the H.264-grid-suppressed features of II.14 (configs/compression_cv_grid16.yaml) is not included here. Given how little the resampling family contributes at any level, it is not expected to change these conclusions.

### II.19 Cross-dataset validation: Google/Jigsaw DeepFakeDetection

Everything so far comes from one dataset, FaceForensics++, so every finding could be specific to its source videos (YouTube news clips), its four generators or its encoding. The test is a second dataset analysed with exactly the same pipeline: DeepFakeDetection (DFD), released by Google and Jigsaw and distributed with FF++ (same access, same raw / c23 / c40 encodings), but with different people (28 paid actors), different scenes (16 recorded scenarios), different cameras (1920 x 1080, 24 fps) and a different face-swap generator. Code: scripts/prepare_dfd.py, configs/dfd50.yaml, scripts/cross_dataset.py, scripts/slurm/dfd_chain.sh.

- Selection (fixed rule, seed 2026, no look at the content): 25 of the 28 actors (all have fakes for at least two scenes), two scenes per actor at random, one fake per original at random - 50 real / fake pairs, 14 scenes, 21 different face donors. The two videos of one actor form one "split pair", so the cross-fitting folds never separate recordings of the same person. Levels c23 and c40 (DFD raw is about 0.7 GB per video). Files are renamed to the FF++ scheme so that the pipeline runs unchanged; the mapping to the DFD names is kept (data/DFD/dfd_mapping.csv).
- Frame alignment had to be solved first. DFD fakes are not index-aligned with their originals: they are shorter (median 714 vs 851 frames), start at a pair-specific frame (median offset 0-622 frames) and in 40 of 49 pairs the offset drifts within the video because the fake skips frames. Comparing fake frame i with original frame i, as for FF++, would compare different moments; the alignment check of Part I would have excluded nearly every pair. New step (dataset.frame_map, src/ffpp_dip/dataset/alignment.py): both videos are decoded in full, and for every fake frame the original frame with the highest PSNR (grey, 192 x 108) is taken - only the face differs between matching frames, so the match is unambiguous (median PSNR 47.7 dB; best match on average 14 dB above the best match more than two frames away). A match is accepted only with PSNR >= 30 dB, a margin >= 0.5 dB and a locally smooth time mapping; 98% of fake frames have one (median 100%). The 32 frames are then sampled among matched fake frames, the original is read at the matched frame, and match key and crop window follow the mapping. Check: an independent face detection on the fake frames overlaps the crop source from the matched original frame with median IoU 0.93 (c23). One pair (actor 22, "secret conversation") was excluded: its fake has only 29 frames. Final data: 49 pairs, all 6,272 crops with a face.
- Everything else is identical to the FF++ compression study: same features (1,134 per crop), resampling with the H.264 macroblock fix of Section II.14, video-level sign-flip tests with BH / BY correction, and the cross-fitted combination of Section II.13. The face crops have a similar scale in both datasets (median crop side 283 px in DFD, 250 px in FF++, both resized to 224), so a difference between the datasets is not a resizing artefact.

Single-feature differences on DFD itself: 569 of 1,134 features are supported at c23 (471 robust under BY) and 438 at c40 (322) - more than for FF++ Deepfakes at the same levels (297 / 223), but all small: the largest |d_av| is 0.38 at c23 and 0.26 at c40 (FF++ Deepfakes at c23: 0.43). The strongest DFD differences are the tails of the Haar HH sub-band (5th percentile up, 95th percentile down, more near-zero coefficients): the fake face has fewer extreme fine-detail coefficients. The same four features are supported for FF++ Deepfakes at c23 with the same sign (d_av 0.19-0.20 in magnitude, about half the DFD effect). The resampling family supports nothing on DFD at either level (as for FF++ at c23 / c40 after the fix).

Do the FF++ findings replicate? For every FF++ method and level, the effect of each feature on FF++ was compared with its effect on DFD at the same level (scripts/cross_dataset.py, replication.csv):

| FF++ method, c23 / c40 | Supported on FF++ | Same sign on DFD | Also supported on DFD, same sign | Spearman of d_av, all features |
|---|---|---|---|---|
| Deepfakes | 297 / 223 | 98% / 96% | 92% / 75% | 0.73 / 0.56 |
| NeuralTextures | 589 / 462 | 90% / 85% | 72% / 67% | 0.69 / 0.49 |
| Face2Face | 653 / 542 | 73% / 77% | 51% / 50% | 0.38 / 0.40 |
| FaceSwap | 11 / 2 | (too few) | - | 0.23 / 0.41 |

- The single-feature findings replicate, and they replicate best for the FF++ method closest to DFD's generator: of the features that separate FF++ Deepfakes from real at c23, 98% move in the same direction on DFD and 92% are also supported there; over all 1,119 common features the effect sizes correlate with rho = 0.73. Conversely, 90% of the features supported on DFD have the same sign as on FF++ Deepfakes. By family the agreement is highest for wavelet (Deepfakes c23: rho = 0.83, 94% replicated) and colour (0.72, 93%), then spatial (0.75, 85%).
- Face2Face, a re-enactment method, agrees least (51% replicated), as expected for a different kind of manipulation; FaceSwap has too few supported features at c23 / c40 on FF++ (11 / 2) for a replication count.
- Compression weakens the agreement (c40: 75% replicated for Deepfakes), in line with the weaker effects at c40 on both datasets.

![Single-feature effects on FF++ (x) and DFD (y), one point per feature, for the two FF++ face-swap methods; dotted line: equal effect.](figures/dfd50/replication_scatter.png)

Do the models transfer? Models were fitted on all FF++ rows of a task and level (logistic regression on all features or one family; best single feature chosen on the training data) and scored every DFD crop of the same level, and vice versa (AUC with a cluster bootstrap over the test set's split pairs):

| Frame AUC (95% CI), all features | c23 | c40 |
|---|---|---|
| Within FF++, real vs any fake (cross-fitted, Section II.13) | 0.64 (0.60-0.67) | 0.62 (0.58-0.66) |
| Within DFD (cross-fitted, same procedure) | 0.62 (0.60-0.65) | 0.59 (0.55-0.63) |
| FF++ (all four) -> DFD | 0.58 (0.55-0.62) | 0.53 (0.50-0.57) |
| FF++ Deepfakes / Face2Face / FaceSwap / NeuralTextures -> DFD | 0.56 / 0.51 / 0.54 / 0.56 | 0.53 / 0.50 / 0.53 / 0.50 |
| DFD -> FF++ Deepfakes / Face2Face / FaceSwap / NeuralTextures | 0.59 / 0.53 / 0.55 / 0.56 | 0.55 / 0.52 / 0.53 / 0.51 |
| Best single feature, FF++ (all four) -> DFD | 0.54 | 0.53 |

- Within DFD the combined model is weak but real: 0.62 at c23 (every one of 20 label permutations lower, 95th percentile 0.54), 0.59 at c40 - similar to FF++ at the same levels.
- Across datasets the combined models lose most of their power: 0.51-0.58 from FF++ to DFD at c23 and 0.50-0.53 at c40, and the same in the other direction. The resampling family transfers nothing (0.49-0.51); wavelet, spatial and colour carry the little that transfers.
- Why do the effects replicate while the models do not? The paired AUC answers it: for the same FF++-trained model, the fake frame scores above its own real frame in 72% (Deepfakes) and 75% (NeuralTextures, all four) of matched DFD pairs at c23, although the frame AUC is only 0.56-0.58. The direction of the change - fake minus real - is shared by the two datasets; what is not shared is the baseline: the real videos of the two datasets differ in these statistics (camera, scene, lighting, encoding) more than a fake differs from its own original, so a threshold learnt on one dataset falls in the wrong place on the other. Within DFD the same holds (frame AUC 0.62, paired AUC 0.82).

![FF++-trained models tested on DFD, per training method and feature family (95% cluster-bootstrap CI), against DFD's own cross-fitted AUC (purple).](figures/dfd50/transfer.png)

Temporal traces on DFD. The clip analysis of Section II.16 was repeated on the same 49 DFD pairs at c23 and c40 (configs/dfd_temporal.yaml; same clip design, features, statistics and models; one crop window per clip from the c23 original, reused at c40). Because DFD fakes skip frames, a clip is used only where its 8 fake frames show 8 consecutive original frames (temporal/extract.py, aligned_clip_starts) - otherwise the real and the fake clip would have different time steps, which would itself look like flicker. 385 of 392 planned clips qualified and had a face. The FF++ side for comparison is the compression study at the same levels (configs/temporal_compression50.yaml). Raw DFD, where FF++ shows the chroma flicker most clearly, could not be used: the download from the FF++ server ran at 10-50 kB/s on 2 December (about 0.7 GB per video).

| Key temporal trace, d_av c23 / c40 | FF++ Deepfakes | FF++ FaceSwap | DFD |
|---|---|---|---|
| Cr texture flicker, face core | 0.36 / 0.10 | 0.62 / 0.15 | -0.23 / -0.08 |
| Brightness flicker, face core (lag-1 change of mean Y) | 2.14 / 0.71 | 0.32 / -0.05 | 0.02 / 0.00 |
| Change after motion compensation, face core | 1.08 / 0.02 | 1.04 / 0.19 | 0.10 / 0.00 |
| Change of the fine luma texture, face core | -0.72 / -0.57 | 0.66 / -0.07 | -0.58 / -0.30 |

- The flicker traces of FF++ Deepfakes and FaceSwap do not recur: on DFD the brightness flicker, the change beyond motion and the chroma-texture flicker are absent or reversed (the fake face flickers slightly less). DFD's fakes are instead too smooth in space and time: less fine detail (clip means of high-pass, Laplacian and Haar HH energy, d_av about -0.9 at c23) and less frame-to-frame variation of that detail (lag-1 change and SD of the high-pass statistics, -0.69 to -0.85) - the pattern of Face2Face and NeuralTextures on FF++, and of Deepfakes' fine luma texture, which changes less from frame to frame on both datasets (FF++ -0.72, DFD -0.58 at c23). 27 of 42 temporal features are supported at c23 and 17 at c40.
- Over all features the effects still agree with FF++ Deepfakes (Spearman 0.68 for the temporal and 0.95 for the clip-mean family at c23), but only 47% of the temporal features supported for FF++ Deepfakes are also supported on DFD with the same sign: what is shared is the general smoothness, not the method-specific flicker.
- Within DFD, clips separate fake from real well (AUC 0.82 at c23, 0.70 at c40; permutation 95th percentile 0.57), but the clip means of the per-frame statistics do as well as the temporal features (0.80 vs 0.81 at c23): on DFD the information lies in the averaged static detail over 8 frames, not in temporal change.
- Clip models transfer much better than frame models: trained on FF++ Deepfakes, the clip model scores DFD with AUC 0.70 at c23 (frame model: 0.56) and a paired AUC of 0.83; trained on DFD, it scores FF++ Deepfakes clips with 0.84 (temporal features alone: 0.91). Models trained on FaceSwap do not transfer, and on the clip means they rank DFD fakes below their originals (0.27): FaceSwap's static traces point the other way.

![Clip models trained on FF++ (per method; all features, clip means only, temporal only) tested on DFD at c23 and c40 (95% cluster-bootstrap CI), against DFD's own cross-fitted clip AUC (purple).](figures/dfd50/temporal_transfer.png)

Limitations: one second dataset, at c23 and c40 only (no raw), 49 pairs, one fake per original; DFD has a single generator, so it tests generalisation across people, scenes and cameras more than across manipulation methods; the time mapping changes which frames are compared (matched moments instead of equal indices) and restricts clips to stretches where the fake skips no frame; and the chroma flicker of Section II.16, which FF++ shows mainly in uncompressed video, could not be tested on DFD without raw data.

Answer to the cross-dataset question: the low-level differences found on FF++ are not an FF++ artefact - most of the differences between FF++ Deepfakes and real video recur with the same sign, and mostly significantly, in a dataset with other people, cameras and a different generator, and the fake faces are again smoother in the finest wavelet detail. But they are small and their absolute level depends on the source video, so models built on them do not transfer between datasets (AUC 0.51-0.58), even though they still rank a fake above its own original in about three quarters of DFD pairs. On consecutive frames the method-specific flicker of FF++ does not recur on DFD, but the general smoothing of fine detail does, and clip models built on it transfer better than frame models (FF++ Deepfakes to DFD: AUC 0.70 vs 0.56; DFD to FF++ Deepfakes: 0.84). Low-level statistics are a consistent description of what manipulation changes, not a dataset-independent detector.

### II.20 Held-out brightness flicker under compression

The follow-up tests whether the Deepfakes brightness-flicker gap remains at c40 and whether its size decreases from c23 to c40. The first ten official FF++ test split pairs outside the 50-target study gave 20 targets and 60 matched real/fake clips per compression level. Each clip has eight consecutive frames. The same frame indices and the face window from the c23 original were used for both videos at each level. For each clip we measured the mean absolute change in mean face-core luminance between consecutive frames, in 8-bit luminance units per frame step.

We averaged matched fake-minus-original differences first within targets and then within official split pairs. The two-sided sign-flip tests enumerate the assignments of signs to the ten split-pair means. The 95% intervals resample these split pairs, and Holm correction covers the two tests.

| Comparison | Mean gap or reduction | 95% bootstrap CI | Positive split pairs | Holm p |
|---|---|---|---|---|
| c40 fake minus original | 0.187 | [0.068, 0.324] | 9/10 | 0.0117 |
| c23 gap minus c40 gap | 0.678 | [0.475, 0.915] | 10/10 | 0.0039 |

The mean gap fell from 0.864 at c23 to 0.187 at c40, a reduction of 78%. The remaining c40 gap supports the main-study finding for the FF++ Deepfakes method. The brightness-flicker effect was near zero on DFD at these levels (Section II.19).

![Deepfakes minus original brightness-flicker gap by compression level on ten held-out FF++ split pairs.](figures/flicker_holdout/brightness_flicker_gap.png)

In a separate scoring check on the same 40 c40 videos, each video supplied its own crop windows. Brightness flicker alone had video AUC 0.825, versus 0.773 for the static logistic model trained on a separate six-split-pair pilot. The difference was 0.053, with a paired split-pair bootstrap interval of [-0.093, 0.173]. The score comparison remains uncertain on this sample. The matched experiment establishes the size and direction of the change without requiring a classification threshold.

### II.21 Controlled all-intra and inter-frame H.264 encoding

For the 20 targets in Section II.20, the original and fake c23 and c40 encodes share only one to three I-frames per target. None meets the four-frame minimum in the alternative sampling manifest. We therefore ran a separate codec pilot from decoded c0 sources. It tests whether forcing intra coding preserves two single-frame descriptors under controlled encoding settings.

We used the first 96 frames of each original and Deepfakes video. For each source, FFmpeg/libx264 produced one all-intra copy and one inter-frame copy at nominal QP 35 with the same preset and pixel format. Scene-cut insertion and adaptive quantization were disabled. The inter-frame encoder allowed two B-frames. We checked that the two encodes have the same presentation timestamps and that frames 12, 36, 60 and 84 are I-frames in the all-intra copy and P/B-frames in the inter-frame copy. At each index the crop from the c0 original was reused for both videos and both encodes. We measured mean absolute Cr high-pass residual and luma Haar HH energy in the face core. Feature drift is the absolute change from the decoded c0 value, averaged within targets and then within split pairs.

The pilot covered six official split pairs (12 targets, 24 source videos and 48 matched real/fake frame pairs per encoding mode). All c0 alignment checks passed and every sampled frame had a valid crop.

| Descriptor | All-intra mean drift | Inter-frame mean drift | Split pairs with less drift in all-intra |
|---|---|---|---|
| Cr high-pass residual magnitude | 0.330 | 0.200 | 0/6 |
| Luma Haar HH energy | 0.516 | 0.447 | 3/6 |

At this QP, inter-frame encoding gave lower Cr drift in every split pair. Haar HH drift was lower on average in the inter-frame encodes and varied by split pair. The c0 fake-minus-original Cr gap was +0.049 and fell near zero under both encodes. The Haar HH gap remained negative (c0 -2.619, all-intra -1.861, inter-frame -2.018). This illustrates that drift from the source and retention of the real/fake gap measure different properties.

The all-intra outputs occupied 27.48 MB versus 2.18 MB for the inter-frame outputs. This descriptive pilot covers short prefixes of one manipulation at one QP. It answers the coding-mode question under fixed quantization settings. Section II.7 instead compares frame types from the distributed encodes, where quantization and frame selection can differ.

### II.22 Recovery audit for excluded Face2Face and NeuralTextures pairs

The matched manifest kept all Deepfakes and FaceSwap pairs but only 32 of 50 pairs for each of Face2Face and NeuralTextures. Comparing the availability inventory with the retained c23 and c40 decoding rows identifies the same 18 omitted targets for both methods. We tested whether horizontal cropping and a fixed time offset could restore a pixel-aligned comparison on these pairs.

For each excluded pair we compared greyscale side strips, away from the centre of the manipulated face. We tested every horizontal offset up to the width difference without resizing. The timing candidates were offsets -3 through +3 and the end-aligned offset. Eight sampled frames selected a candidate and eight interleaved held-out frames checked it. A fit had to reach median held-out PSNR of at least 30 dB and stay within 0.5 dB of the best candidate on at least 80% of the held-out frames. The selected crop had to beat other positions by 0.2 dB. When the initial and end-aligned frame ranges were too far apart to share a sample, they were checked separately and recovery required a unique passing segment.

| Input | Face2Face recovered | NeuralTextures recovered | Total |
|---|---:|---:|---:|
| c23 full videos | 16 / 18 | 18 / 18 | 34 / 36 |
| c40 full videos | 14 / 18 | 16 / 18 | 30 / 36 |
| c0 prefixes, two targets | 2 / 2 | 2 / 2 | 4 / 4 |

All 30 pairs recovered at both compressed levels agree on the horizontal crop and time offset. In every accepted mapping the original crop is horizontally centred and the offset is zero. Two longer Face2Face files, targets 241 and 339, both match at the start and the end, so neither has a unique registration. Four further c40 fits from targets 830 and 992 agree with the c23 geometry and timing but fall below the chosen 30 dB floor. A two-target c0 pilot checked the first 48 frames of each excluded pair using lossless packet copies. It validates both a same-width pair geometry (253) and the 854-to-832-pixel centre crop (469) for both manipulation methods.

![Median held-out side-strip PSNR for the 36 audited pairs at c23 and c40. Crosses identify the two Face2Face pairs with more than one passing time offset. Four c40 fits fall below the 30 dB floor.](figures/pair_recovery/heldout_psnr.png)

The output in results/pair_recovery records valid frame ranges and crop coordinates. This establishes that most previously excluded videos can be aligned under this protocol. The main inference and AUC analysis still use 164 pairs. Estimating how the exclusions changed the reported effects requires feature extraction and evaluation for the expanded sample. The c0 prefix check only supports recovery on the tested segments.

## III. Problems found on real data and how they were handled

- DFD fakes (Section II.19) are shorter than their originals, start at a pair-specific frame and skip frames, so equal frame indices do not show the same moment; a per-frame time mapping by PSNR (dataset.frame_map) replaces the alignment check there (98% of fake frames matched, 1 of 50 pairs excluded). The DFD data and results live in ~/dip_dfd on ADA because /share1 was at its file quota.
- Pair geometry and timing: Face2Face and NeuralTextures can have a narrower width, and fakes can take the source video's length. A resolution and temporal-alignment check runs before frame sampling. The follow-up verified common-width and time offsets for 34 of 36 exclusions at c23 and 30 at c40 (Section II.22).
- Block-coding traces in c0: FF++ c0 videos are lossless re-encodes of lossily compressed YouTube videos; with the paper's setting for uncompressed images, 96.6% of real crops were called resampled at d/N = k/8. The paper's compressed-image setting (TV residual, kN/8 suppression) is used at every level.
- Compute: the IIIT ADA cluster's compute nodes cannot see the /share1 storage, so each job stages its own study's data and outputs to node-local scratch and writes back without overwriting newer files (an early version that copied all studies back overwrote newer pilot results; this was found, fixed and the affected steps re-run). The spectral-correlation step was re-implemented with FFTs (O(N^2 log N) instead of O(N^3), identical values to 1e-9), cutting the resampling run time about five-fold.
- The local suite passes 143 tests covering preparation, signal extraction, the H.264 grid rule, redundancy, grouped evaluation, temporal clips, DFD alignment and transfer, and recovery of crop and end-aligned offsets.
- Storage quota: /share1 allows 3,000 files per user. When it filled up, the first combination job finished but could not copy its results back, and the staging script then deleted the scratch copy; the script now keeps the job directory whenever a copy-back fails, and the job was re-run after space was freed.

## IV. Limitations

- 50 target videos (32-50 usable pairs per method) are a subset of FF++ (1,000 targets); results describe this subset and our preprocessing choices (crop window from the original, 1.3x box, 224 x 224 resize for the wavelet, spatial and colour branches, luma for the spatial branch).
- The recovery audit validates spatial and temporal registration for most excluded pairs. Selection bias in the original estimates remains an open question until the recovered pairs are incorporated into feature extraction and evaluated alongside the original cohort.
- Supported differences are small relative to between-video variation and overlap heavily; they are statements about distributions, not detector performance. Generalisation was tested on one second dataset only (DFD, 49 pairs, c23 / c40, a single generator; Section II.19): the effects replicate, the frame models do not transfer; the temporal comparison is limited to c23 / c40 because raw DFD could not be downloaded at a usable speed.
- Features within a family are strongly correlated, so counts of supported features overstate the number of independent findings - by a factor of about 2-4 (Section II.15: 1,742 supported c0 features, about 400 effective independent tests, 540-750 clusters at |rho| >= 0.8). These estimates rest on frame-level correlations (upper bounds) and a clustering threshold.
- The resampling detector's JPEG handling removes the 8 x 8 grid distances but not the 16 x 16 H.264 macroblock grid, which causes most of its detections on real, Deepfakes, Face2Face and FaceSwap crops (Section II.10); the NeuralTextures signature is unaffected by this. The fix in Section II.14 suppresses that grid too and removes these false alarms, at the cost of about a third of the testable distances (lower sensitivity to genuine resampling, visible in the positive control); the original results are kept alongside.
- The resampling thresholds were calibrated by the authors on 600 x 600 photographs; continuous NFA values are reported alongside decisions. Our implementation reproduces the authors' reference code on their example images (Section II.12), but that check covers rank and no preprocessing only - the TV preprocessing used for c23/c40 is a separate C++ program in the authors' repository and was validated only by our own tests.
- The combination models (Sections II.13, II.17 and II.18) are evaluated on 25 split pairs, so their AUCs carry intervals of about +-0.05, and a permutation test with n permutations cannot show p below 1/(n + 1) (0.048 for the 20 of II.13 and II.18). They measure joint information in this subset, not the performance of a deployable detector. Section II.18 uses the original resampling features; its rerun with the H.264-grid-suppressed features of II.14 is not included, which matters little because the resampling family contributes almost nothing at any level.
- The single-frame analyses aggregate frames per video. The eight-frame clips in Section II.16 measure temporal change with the frame types supplied by FF++. Only 0.5-0.7% of uniformly sampled frames are I-frames. The controlled pilot in Section II.21 uses six split pairs of Deepfakes at one QP and compares encodes of the same c0 prefixes.

## V. Conclusions

Classical, explicitly defined image statistics do capture real-vs-fake differences in FaceForensics++, and most pilot findings remained supported when the sample expanded from 10 to 50 targets. A separate held-out test confirms the Deepfakes brightness-flicker result in Section II.20. They are method-specific rather than universal: each manipulation leaves its own combination of frequency, multi-scale spatial, resampling and colour traces, and no single per-frame property changes for all four (only a temporal one does, Section II.16). The traces are small shifts within large natural variation between videos, which is why they are weak as stand-alone detectors - but combined, mainly through chrominance-residual and multi-scale spatial statistics, they separate real from fake frames of unseen videos well (AUC 0.75-0.96 at c0). Moderate compression (c23) preserves most of them; heavy compression (c40) erases FaceSwap's traces and the resampling signature but leaves much of the wavelet, spatial and colour evidence of the other methods. With the H.264 grid suppressed (Section II.14), the resampling detector is specific at every level and confirms the NeuralTextures resampling signature in uncompressed video only. The joint information of the features shrinks with compression (AUC 0.57-0.72 at c40), and the advantage of combining families largely disappears except for Deepfakes (Section II.18). What survives is mainly the multi-scale spatial evidence; the fine chrominance evidence that dominates at c0 does not survive. Transfer between levels is therefore asymmetric. A combination learned on uncompressed video still achieves most of what is achievable at c40, but one learned on heavily compressed video fails on uncompressed video. A model trained on all levels pooled is as good as level-specific models at c23 and c40. Consecutive frames add the strongest evidence in this study (Section II.16): chrominance texture flicker in the face, common to all four methods, plus method-specific brightness flicker (Deepfakes, FaceSwap) or excess temporal smoothness (Face2Face, NeuralTextures), confined to the face and largely removed by heavy compression. A second dataset (Section II.19, Google/Jigsaw DeepFakeDetection) shows that the single-frame differences are not an FF++ artefact - most FF++ Deepfakes differences recur with the same sign on other actors, cameras and a different generator - but that their absolute level is dataset-specific, so frame models built on them do not transfer between datasets (AUC 0.51-0.58); the method-specific temporal flicker does not recur on DFD either, while the smoothing of fine detail does, and clip models transfer better (0.70-0.84). Finally, handling the sampling structure correctly matters as much as the features: treating frames as independent would have produced thousands of spurious findings.

## Appendix: reproducibility

- Code and this report: github.com/Saloni-go/Dip_Project. Configurations: configs/pilot.yaml, configs/compression_study.yaml (Part I), configs/main50.yaml, configs/compression50.yaml (Part II). One SLURM chain per study: scripts/slurm/submit_chain.sh. Section II.13: scripts/slurm/combination.sbatch with configs/compression50.yaml (scikit-learn 1.5.2). Section II.16: scripts/slurm/temporal.sbatch with configs/temporal_pilot.yaml, configs/temporal50.yaml and configs/temporal_compression50.yaml, then scripts/temporal_summary.py and scripts/temporal_flicker_figure.py (outputs in ~/dip_ffpp_results/outputs/{main50,compression50}/*temporal* on ADA). Section II.19: python scripts/prepare_dfd.py --out ~/dip_dfd/data/DFD, then bash scripts/slurm/dfd_chain.sh (configs/dfd50.yaml; validation, faces, branches, statistics, combination, then scripts/slurm/cross_dataset.sbatch running scripts/cross_dataset.py; outputs in ~/dip_dfd/outputs/dfd50 on ADA). Result tables of all Part II studies: results/ in the repository; full outputs: the project's Google Drive folder. Section II.15: scripts/independent_findings.py on the effects and branch tables (outputs in ~/dip_ffpp_results/independence/ on ADA). Section II.14: scripts/slurm/grid16_fix.sbatch with configs/main50_grid16.yaml and configs/compression50_grid16.yaml, then scripts/grid16_comparison.py; its outputs (resampling_grid16/, evaluation_grid16/, combination_grid16/) are on ADA in ~/dip_ffpp_results/outputs/{main50,compression50}/ because /share1 was near its file quota.
- Data: FaceForensics++ (official access, EU2 server), first 10 / 50 entries of the official file list, c0 / c23 / c40.
- Outputs: /share1/saloni.goyal/dip_ffpp/outputs/{pilot,compression,main50,compression50}/ - validation reports, pair alignment, face index, per-branch features (Parquet), statistics (evaluation/runs/*/effects.csv with raw p-values and BH / BY / Holm q-values), experiment tables, combination/ (metrics.csv with per-configuration AUCs and bootstrap intervals, predictions.parquet, null.csv, importance.csv). Every statistics run stores its configuration, git commit, package versions and the SHA-256 of each input table.
- Section II.17: scripts/slurm/combination_cv.sbatch (configs/combination_cv.yaml), section built by reports/build_combination_cv_section.py. Section II.18: scripts/slurm/compression_cv.sbatch (configs/compression_cv.yaml; H.264-grid variant configs/compression_cv_grid16.yaml), section built by reports/build_compression_cv_section.py (docs/compression_cv.md). Interpretation paragraphs: reports/part2_combination_cv_discussion.md and reports/part2_compression_cv_discussion.md. Design diagrams and the contrast summary: reports/make_cv_figures.py.
- Report: reports/final_report.md is assembled by reports/assemble_final.py and rendered by reports/build_report.py; the pilot report is kept unchanged in reports/pilot_report.pdf.
- Follow-ups in Sections II.20 and II.21 use configs/flicker_holdout.yaml, scripts/flicker_hypothesis.py and scripts/iframe_codec_pilot.py. The summary results are in results/flicker_holdout and results/iframe_codec_pilot.
- Section II.22 uses scripts/audit_pair_recovery.py. The input keys come from the original availability and frame-alignment exports. The c23, c40, and c0 prefix diagnostics are in results/pair_recovery.
- References: Marini, Berretti and Caldelli (2026), Frontiers in Imaging 5; Zhang et al. (2025), JISA 89, 103965; Li et al. (2025), TechRxiv doi:10.36227/techrxiv.174235422.29936668/v1; Talib et al. (2025), Multimedia Tools and Applications 84, 35513-35531; Rossler et al. (2019), FaceForensics++, ICCV; Gonzalez and Woods, Digital Image Processing, 4th ed., Pearson (2018) - DFT, wavelet, Laplacian/Sobel, colour-model and histogram fundamentals used throughout.
