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

Limitations: one second dataset, at c23 and c40 only (no raw), 49 pairs, one fake per original; DFD has a single generator, so it tests generalisation across people, scenes and cameras more than across manipulation methods; the time mapping changes which frames are compared (matched moments instead of equal indices), and the temporal analysis of Section II.16 was not repeated because DFD fakes skip frames, so consecutive fake frames are not consecutive in the original.

Answer to the cross-dataset question: the low-level differences found on FF++ are not an FF++ artefact - most of the differences between FF++ Deepfakes and real video recur with the same sign, and mostly significantly, in a dataset with other people, cameras and a different generator, and the fake faces are again smoother in the finest wavelet detail. But they are small and their absolute level depends on the source video, so models built on them do not transfer between datasets (AUC 0.51-0.58), even though they still rank a fake above its own original in about three quarters of DFD pairs. Low-level statistics are a consistent description of what manipulation changes, not a dataset-independent detector.
