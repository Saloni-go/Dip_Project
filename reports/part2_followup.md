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
