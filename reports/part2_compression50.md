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
