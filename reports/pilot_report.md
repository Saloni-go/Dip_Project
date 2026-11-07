# Classical Digital Image Processing for Analysing Facial Deepfake Artifacts
Pilot study: 10 FaceForensics++ target videos, four manipulation methods, compression levels c0 / c23 / c40
CS7.404 Digital Image Processing - project report (part 1 of 2: pilot)
Saloni Goyal (2023115001), Nilanjana De (2023115002), Shravani K (2023115009)
7 November 2026 - code: github.com/Saloni-go/Dip_Project

## 1. Summary

We asked which measurable low-level properties of individual video frames differ between real and manipulated FaceForensics++ (FF++) faces, using classical image processing only (no learned features, no classifier). Four analysis branches, each based on a published method, were implemented and run on a pilot of 10 FF++ target videos (the first 10 entries of the official file list), their manipulated versions by Deepfakes, Face2Face, FaceSwap and NeuralTextures, and all three compression levels. A larger run with 50 target videos is in progress and will be reported in part 2; this pilot is exploratory.

- Frames of one video are strongly correlated (median intra-class correlation of real-vs-fake differences 0.53, design effect about 18). Treating frames as independent would declare 3,384 of 4,536 c0 tests significant; at the correct unit (video pairs) 1,299 have raw p < 0.05 and 467 survive Benjamini-Hochberg correction with a bootstrap interval excluding zero. None survives the dependence-robust Benjamini-Yekutieli correction - with 7-10 video pairs every result below is a lead, not a conclusion.
- Differences are method-specific. No feature differed for all four methods. Face2Face changed many wavelet (99) and spatial (212) features; NeuralTextures changed wavelet features (135, three of them strong); Deepfakes and FaceSwap showed almost nothing in these families; colour statistics showed nothing for any method.
- The clearest single signal is the resampling detector of Li et al. on NeuralTextures at c0: 78% of NeuralTextures crops were flagged as resampled against 6% of real crops, in the same direction for all 7 video pairs (overlap of real and fake distributions 31%).
- Compression removes most signals. From c0 to c23 the wavelet and spatial signals of Face2Face and NeuralTextures largely survive, the resampling signal does not; at c40 only NeuralTextures wavelet features remain, and the resampling detector flags 68% of real crops.
- Running on real data exposed four properties of FF++ that a careful analysis must handle: manipulated videos can differ in width and length from their originals, FF++ "lossless" c0 videos carry block-coding traces of their YouTube sources, and frame-type structure differs strongly between c0 and c23/c40.

## 2. Data and experimental design

### 2.1 Dataset and download

FF++ was obtained through the official access procedure and download script (EU2 server). The pilot uses the first 10 entries of the official filelist.json (5 split pairs; target ids 585, 599, 469, 481, 183, 253, 672, 720, 866, 878) for the originals and all four methods, at c0 (raw), c23 and c40: 150 videos, 6.2 GB. Every file was verified against the server's size (byte-exact), fully decoded, and checked for missing, duplicate or partial files - all 150 passed.

| Property (c0) | Value |
|---|---|
| Videos | 50 (10 originals + 4 x 10 manipulated) |
| Frames | 23,330 (359-736 per video), all decodable |
| Frame rate | 30 fps |
| Resolutions | 1280x720 (35), 1920x1080 (5), 854x480 (3), 656x480 (3), 832x480 (2), 640x480 (2) |
| Codec | H.264, lossless (c0); CRF 23 (c23), CRF 40 (c40) |

### 2.2 Pairing of real and manipulated videos

FF++ names a manipulated video <target>_<source>: the target video provides background, pose and timing, the source provides identity (Deepfakes, FaceSwap) or expressions (Face2Face, NeuralTextures). The pixel-aligned real counterpart of a fake is therefore the original target video, and frame i of the fake should show the same moment as frame i of the original. On real data this was not always true, so it was checked rather than assumed:

- Resolution: Face2Face and NeuralTextures crop the width to a multiple of 16 (854 to 832 px for target 469, 656 to 640 px for 720). These 4 pairs cannot be compared pixel by pixel and were excluded.
- Length: a fake often has the length of its source video, and Face2Face fakes can be longer than their target. An alignment check compared fake frame i with original frames i-3...i+3 (PSNR, grey, downscaled). 34 of 36 checked pairs are aligned at offset 0 (median PSNR at offset 0: 37.0 dB), including 12 of the 14 pairs with different lengths - the extra frames are only at the end. Two pairs (Face2Face and NeuralTextures of target 253) were ambiguous and excluded.

Result: 34 of 40 pairs usable at every compression level (Deepfakes 10, FaceSwap 10, Face2Face 7, NeuralTextures 7). Excluded pairs are listed in the validation report and never silently dropped.

### 2.3 Frame sampling and face preprocessing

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

## 3. Methods

All features are explicitly defined statistics (mean, variance, energy, percentiles, kurtosis, histogram entropy, ...) computed per crop; full definitions are in docs/ of the repository.

### 3.1 Frequency domain: Haar wavelets (Marini et al., 2026)

One-level 2-D Haar DWT of each RGB channel of the 224 x 224 crop (12 sub-bands LL, LH, HL, HH of 112 x 112). Per sub-band: mean, variance, energy, relative energy, absolute mean, skew, kurtosis, percentiles, near-zero fraction and histogram entropy - 246 features. The paper's ResNet-50 is not used.

### 3.2 Spatial domain: Laplacian pyramid and gradients (Zhang et al., 2025, MLPN)

Five-level Laplacian pyramid of the luma channel (residuals at 224, 112, 56, 28 and 14 px), Sobel gradient magnitude and orientation statistics and the Laplacian operator response at every level - 479 features. Only these classical components of MLPN are used; no XceptionNet, no localisation network.

### 3.3 Resampling traces: spectral correlation with false-alarm control (Li et al., 2025)

Content suppression, 2-D DFT, Pearson correlation of non-overlapping spectral patches at every distance d, counting of local correlation maxima, binomial Number of False Alarms (NFA), suppression of JPEG/block distances kN/8 and bidirectional cross-validation, implemented from the paper (parameters it does not state taken from the authors' code). It is applied to the native-resolution crop window, because the 224 resize is itself a resampling. Features: minimum log10 NFA, most significant distance, peak shares, and decisions at epsilon = 1 - 17 features.

### 3.4 Colour: luminance and chrominance residuals (Talib et al., 2025)

OpenCV YCbCr, LAB and HSV; luminance {Y, L, V} and chrominance {Cb, Cr, a, b, H, S} (plus RGB) and their high-pass residuals with the paper's kernel [[0,-1,0],[-1,4,-1],[0,-1,0]] - 392 features. The paper's DenseNet models are not used.

### 3.5 Statistics

Each manipulated video is paired with its original, and frames are matched by index, so the independent unit is the video pair, not the frame. For every feature, method and compression level the per-video mean difference D (fake - real) is tested with an exact sign-flip permutation test (exchangeability of real/fake within a pair); the effect size is d_av = mean D / between-video SD, with cluster (video) bootstrap 95% intervals. Benjamini-Hochberg FDR is applied within each feature family x method x level; Benjamini-Yekutieli (arbitrary dependence) and Holm are reported as stricter checks. A feature is "supported" if BH q < 0.05, its bootstrap interval excludes 0 and at least 5 videos are available. Overlap (overlap coefficient, paired AUC) is reported because a statistically supported shift with heavy overlap does not separate individual frames. The smallest possible p-value with n video pairs is 2/2^n (0.002 for 10 pairs, 0.016 for 7).

## 4. Results (c0)

### 4.1 Frames are not independent observations

| Test level (c0, 4,536 tests) | p < 0.05 or supported |
|---|---|
| Frame-level Wilcoxon, frames treated as independent (naive) | 3,384 |
| Video-level sign-flip test, raw p | 1,299 |
| Supported (BH q < 0.05 + bootstrap CI excludes 0) | 467 |
| Benjamini-Yekutieli q < 0.05 | 0 |

The median intra-class correlation of the frame differences is 0.53 and the median design effect 17.5: 32 frames of a video carry roughly the information of two independent observations. The naive frame-level analysis overstates the evidence by more than an order of magnitude.

![Clustered (video-level) versus naive (frame-level) p-values at c0. Points far below the diagonal are features that only look significant when correlated frames are counted as independent.](figures/pilot/clustering_c0.png)

### 4.2 Overview by family and method

Number of features with a supported real-vs-fake difference at c0 (video pairs: Deepfakes 10, Face2Face 7, FaceSwap 10, NeuralTextures 7):

| Family (features) | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|
| Wavelet (246) | 0 | 99 | 0 | 135 (3 strong, 32 moderate) |
| Spatial (479) | 0 | 212 | 0 | 0 |
| Resampling (17) | 0 | 0 | 8 (moderate) | 13 (strong) |
| Colour (392) | 0 | 0 | 0 | 0 |

Effect sizes relative to the between-video spread are mostly small (median |d_av| 0.03-0.21 per family and method): scenes differ far more from each other than a fake differs from its original. Supported features are therefore usually consistent but small shifts (large paired d_z, small d_av).

![Distribution of |d_av| over all features of each family, per method (c0): most real-vs-fake shifts are small relative to the differences between videos.](figures/pilot/effect_by_family_c0.png)

### 4.3 Wavelet sub-bands

The strongest wavelet differences are for NeuralTextures in the diagonal detail band: the share of detail energy in HH drops for the fake (G channel: d_av = -1.13, 95% CI [-2.96, -0.79], all 7 videos, p = 0.016; B channel d_av = -0.97), i.e. NeuralTextures faces are smoother at the finest diagonal scale. Face2Face shifts the lower tail of the horizontal-detail coefficients (LH 1st percentile, d_z about 3, d_av about 0.3) - consistent but small relative to scene variation. Supported Face2Face/NeuralTextures features span all bands (HH 71, LH 69, HL 58, LL 36).

![Haar sub-bands of a matched real/NeuralTextures pair: crops and |fake - real|, then per channel LL and the detail bands for real and fake and their |fake| - |real| difference (blue = weaker in the fake).](figures/pilot/subbands_NeuralTextures.jpg)

### 4.4 Laplacian pyramid and gradients

All 212 supported spatial features belong to Face2Face, spread over every pyramid level and all four map types (Gaussian levels, Laplacian residuals, gradient magnitude, Laplacian response). The effects are small (|d_av| at most 0.43) but consistent across the 7 videos. For NeuralTextures the fine-scale Laplacian response energy drops consistently (d_z = -4.4) but misses the FDR threshold (q = 0.058) - a candidate for the 50-video run.

![Paired effect size of residual / gradient energy across pyramid scales (0 = finest) for each method.](figures/pilot/scale_profile.png)

### 4.5 Resampling traces

First run (finding). With the paper's setting for uncompressed images (rank transform, no JPEG handling), 96.6% of real crops were called resampled, and for 99.1% of them the most significant distance satisfied d/N = k/8 (chance level about 16%). These are 8 x 8 block-coding peaks: FF++ c0 videos are lossless re-encodes of YouTube videos that were already lossily compressed. The paper's setting for compressed images (TV residual, suppression of the kN/8 distances) was therefore used at every level; it removed the block peaks (1.9% of detections at k/8).

| Crops called resampled (c0) | Real | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|---|
| epsilon = 1 (a contrario default) | 5.9% | 1.6% | 1.8% | 1.9% | 78.1% |
| authors' threshold (uncalibrated for faces) | 0% | 0% | 0% | 0% | 46.4% |

NeuralTextures is the only method the detector picks out: the minimum log10 NFA falls from 0.82 (real) to -13.9 (fake), in the same direction for all 7 pairs (d_av = -1.39, CI [-6.5, -1.1], p = 0.016, q = 0.020), with an overlap coefficient of 0.31 and the fake lower in 89% of matched frames. This fits how NeuralTextures works - the face region is re-rendered and resized back into the frame. For FaceSwap the fakes are slightly less "resampled" than the real crops (moderate, d_av = 0.87). The positive control (the 224 crops, resized from about 348 px with area interpolation) detected the expected distance in only about one third of crops; strongly anti-aliased downscaling is hard for this method, as the paper also reports.

![Resampling detection rates (Wilson 95% intervals) for the native crops and the 224-crop positive control.](figures/pilot/detection_rates.png)

![Matched real / NeuralTextures pair: native crop, TV residual, spectrum, and log10 NFA(d) along both axes and after cross-validation. Dashed: epsilon = 1.](figures/pilot/resampling_example_NeuralTextures.jpg)

### 4.6 Colour channels and residuals

No colour feature is supported for any method. Some chrominance residual statistics move consistently in single methods (FaceSwap Cr residual energy: fake higher in 99% of matched frames, d_av = 0.99, raw p = 0.002) but do not survive correction within the 392-feature colour family. Luminance and chrominance were analysed as separate families; neither shows supported effects at c0.

![Real-vs-fake effect size (median and maximum |d_z|) for luminance, chrominance and RGB, raw channels and high-pass residuals.](figures/pilot/luma_vs_chroma.png)

### 4.7 Common versus method-specific artifacts

| Family (c0) | common to all 4 | shared by 2-3 | specific to 1 | opposite signs | none |
|---|---|---|---|---|---|
| Wavelet | 0 | 78 | 74 | 2 | 92 |
| Spatial | 0 | 0 | 212 | 0 | 267 |
| Resampling | 0 | 0 | 5 | 8 | 4 |
| Colour | 0 | 0 | 0 | 0 | 392 |

No feature differs consistently for all four methods. Effect-size profiles of Deepfakes, Face2Face and FaceSwap resemble each other in the resampling family (Spearman 0.76-0.96) while NeuralTextures runs in the opposite direction (-0.63 to -0.68). Direct method-vs-method tests on the same target videos find 219 wavelet, 47 spatial, 41 resampling and 116 colour features that differ between some pair of methods (BH q < 0.05 within family and pair).

## 5. Compression (c0 vs c23 vs c40, same 10 targets, identical crops)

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

### 5.1 Video decoding and frame sampling

- Index-to-time conversion is exact (maximum error 0.3 microseconds) and ffprobe and OpenCV agree on every frame count.
- Frame types differ completely between levels: c0 is 0.7% I-frames and 99.3% P-frames; c23 and c40 are 0.7% I, 25.1% P and 74.2% B-frames. An I-frame-only analysis would have about one frame per video and was not pursued; no frame-type dependence of compression changes was detected (0 of 11,340 tests), but this test has little power with so few I-frames.
- 98.3% of sampled frames are identical moments in the c0 and c23/c40 copies (best match at offset 0; median PSNR to c0 43.8 dB at c23, 33.8 dB at c40); 1.7% best match a neighbouring frame, possibly near-static scenes.

![Share of I, P and B frames among the sampled frames per compression level and category.](figures/pilot/frame_types.png)

## 6. Problems found on real data and how they were handled

- Pair geometry and timing (Section 2.2): resolution check plus a PSNR-based temporal alignment check; 6 of 40 pairs excluded and listed.
- Block-coding traces in c0 (Section 4.5): switched the resampling branch to the paper's compressed-image setting at every level and documented the decision.
- Compute environment (IIIT ADA cluster): compute nodes cannot see the /share1 storage, so every job stages its study's data and outputs to node-local scratch and writes results back. An early version copied all studies back and overwrote newer pilot results; it was fixed to stage only the job's own study and never overwrite newer files, and the affected pilot steps were re-run.
- One cluster node with full scratch disks was excluded; one JSON bug in the decoding summary was fixed. 104 automated tests (synthetic videos) pass.

## 7. Limitations

- 10 target videos (7-10 usable pairs per method): low power, wide intervals, no result survives the dependence-robust correction. Absence of a supported difference is not evidence of no difference.
- Effects describe this FF++ subset and our preprocessing choices (crop window from the original, 1.3x box, 224 resize for three branches, luma for the spatial branch); they are not detector performance and do not show generalisation.
- Features within a family are strongly correlated, so counts of supported features overstate the number of independent findings (redundancy groups are reported in the shortlist tables).
- The resampling thresholds were calibrated by the authors on 600 x 600 photographs, not face crops; continuous NFA values are reported alongside. Our implementation has been validated by synthetic tests and the FF++ diagnostics; a numerical comparison with the authors' reference code is pending.
- Frames are aggregated per video; within-video temporal structure is not modelled.

## 8. Conclusions and next steps

Classical, explicitly defined image statistics do show real-vs-fake differences in FaceForensics++, but in the pilot they are method-specific rather than universal: Face2Face leaves consistent wavelet and multi-scale spatial traces, NeuralTextures leaves a resampling signature and reduced fine-scale diagonal detail, while Deepfakes and FaceSwap leave little in these feature families and colour statistics show nothing robust. Most signals survive moderate compression (c23) and disappear at c40, with the NeuralTextures wavelet signal the most robust and the resampling signal the most fragile. Correct handling of the sampling structure matters: counting frames as independent would have produced thousands of spurious "significant" features.

Part 2 repeats the identical pipeline on 50 target videos (25 split pairs, c0/c23/c40) to test these pilot findings with adequate power.

## Appendix: reproducibility

- Code: github.com/Saloni-go/Dip_Project (configs/pilot.yaml, configs/compression_study.yaml; SLURM chain scripts/slurm/submit_chain.sh).
- Outputs: /share1/saloni.goyal/dip_ffpp/outputs/{pilot,compression}/ - validation report, pair alignment, face index, per-branch features (Parquet), statistics (evaluation/runs/*/effects.csv with raw p-values and BH/BY/Holm q-values), experiment tables; figures in visualizations/.
- Each statistics run stores its full configuration, git commit, package versions and SHA-256 of every input table.
- References: Marini, Berretti and Caldelli (2026), Frontiers in Imaging 5; Zhang et al. (2025), JISA 89, 103965; Li et al. (2025), TechRxiv doi:10.36227/techrxiv.174235422.29936668/v1; Talib et al. (2025), Multimedia Tools and Applications 84, 35513-35531; Rossler et al. (2019), FaceForensics++, ICCV.
