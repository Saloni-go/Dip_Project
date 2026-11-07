## III. Problems found on real data and how they were handled

- Pair geometry and timing: Face2Face / NeuralTextures crop the width to a multiple of 16, and fakes can take the source video's length. A resolution check and a PSNR-based temporal alignment check (offsets -3...+3 and the end-aligned offset) run before frame sampling; excluded pairs are listed (pilot 6 of 40, main study 36 of 200).
- Block-coding traces in c0: FF++ c0 videos are lossless re-encodes of lossily compressed YouTube videos; with the paper's setting for uncompressed images, 96.6% of real crops were called resampled at d/N = k/8. The paper's compressed-image setting (TV residual, kN/8 suppression) is used at every level.
- Compute: the IIIT ADA cluster's compute nodes cannot see the /share1 storage, so each job stages its own study's data and outputs to node-local scratch and writes back without overwriting newer files (an early version that copied all studies back overwrote newer pilot results; this was found, fixed and the affected steps re-run). The spectral-correlation step was re-implemented with FFTs (O(N^2 log N) instead of O(N^3), identical values to 1e-9), cutting the resampling run time about five-fold.
- 108 automated tests (synthetic videos: pairing, alignment, sampling, face crops, every branch, statistics) pass.

## IV. Limitations

- 50 target videos (32-50 usable pairs per method) are a subset of FF++ (1,000 targets); results describe this subset and our preprocessing choices (crop window from the original, 1.3x box, 224 x 224 resize for the wavelet, spatial and colour branches, luma for the spatial branch).
- Supported differences are small relative to between-video variation and overlap heavily; they are statements about distributions, not detector performance, and nothing here shows generalisation to other generators or datasets.
- Features within a family are strongly correlated, so counts of supported features overstate the number of independent findings.
- The resampling detector's JPEG handling removes the 8 x 8 grid distances but not the 16 x 16 H.264 macroblock grid, which causes most of its detections on real, Deepfakes, Face2Face and FaceSwap crops (Section II.10); the NeuralTextures signature is unaffected by this.
- The resampling thresholds were calibrated by the authors on 600 x 600 photographs; continuous NFA values are reported alongside decisions. Our implementation reproduces the authors' reference code on their example images (Section II.12), but that check covers rank and no preprocessing only - the TV preprocessing used for c23/c40 is a separate C++ program in the authors' repository and was validated only by our own tests.
- Frames are aggregated per video; temporal structure within a video is not modelled. Only 0.5-0.7% of sampled frames are I-frames, so an I-frame-only analysis was not feasible.

## V. Conclusions

Classical, explicitly defined image statistics do capture real-vs-fake differences in FaceForensics++, and with adequate sampling these differences are statistically robust and reproducible from a 10-video pilot to a 50-video study. They are method-specific rather than universal: each manipulation leaves its own combination of frequency, multi-scale spatial, resampling and colour traces, and no single low-level property changes for all four. The traces are small shifts within large natural variation between videos, which is why they are useful as inputs to be combined rather than as stand-alone detectors. Moderate compression (c23) preserves most of them; heavy compression (c40) erases FaceSwap's traces and the resampling signature but leaves much of the wavelet, spatial and colour evidence of the other methods. Finally, handling the sampling structure correctly matters as much as the features: treating frames as independent would have produced thousands of spurious findings.

## Appendix: reproducibility

- Code and this report: github.com/Saloni-go/Dip_Project. Configurations: configs/pilot.yaml, configs/compression_study.yaml (Part I), configs/main50.yaml, configs/compression50.yaml (Part II). One SLURM chain per study: scripts/slurm/submit_chain.sh.
- Data: FaceForensics++ (official access, EU2 server), first 10 / 50 entries of the official file list, c0 / c23 / c40.
- Outputs: /share1/saloni.goyal/dip_ffpp/outputs/{pilot,compression,main50,compression50}/ - validation reports, pair alignment, face index, per-branch features (Parquet), statistics (evaluation/runs/*/effects.csv with raw p-values and BH / BY / Holm q-values), experiment tables. Every statistics run stores its configuration, git commit, package versions and the SHA-256 of each input table.
- Report: reports/final_report.md is assembled by reports/assemble_final.py and rendered by reports/build_report.py; the pilot report is kept unchanged in reports/pilot_report.pdf.
- References: Marini, Berretti and Caldelli (2026), Frontiers in Imaging 5; Zhang et al. (2025), JISA 89, 103965; Li et al. (2025), TechRxiv doi:10.36227/techrxiv.174235422.29936668/v1; Talib et al. (2025), Multimedia Tools and Applications 84, 35513-35531; Rossler et al. (2019), FaceForensics++, ICCV; Gonzalez and Woods, Digital Image Processing, 4th ed., Pearson (2018) - DFT, wavelet, Laplacian/Sobel, colour-model and histogram fundamentals used throughout.
