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

<!-- COMP50 -->
