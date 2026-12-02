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
