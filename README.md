# Classical Digital Image Processing for Analysing Facial Deepfake Artifacts

CS7.404 — Digital Image Processing, IIIT Hyderabad

This project examines how facial manipulation changes low-level image properties and how H.264 compression affects these changes. We compare matched original and manipulated face crops using Haar wavelets, multiscale spatial filters, spectral resampling detection, and colour statistics. We also study temporal differences across consecutive frames and evaluate whether the measured effects recur on a second dataset. Simple classifiers are used to assess the predictive value of handcrafted features rather than develop a new deepfake detector.

## Team

- Saloni Goyal (2023115001)
- Nilanjana De (2023115002)
- Shravani K (2023115009)

## Datasets

| Dataset | Sample | Compression |
| --- | --- | --- |
| FaceForensics++ (FF++) | 50 original targets, 164 usable real–fake pairs | c0, c23, c40 |
| Google/Jigsaw DeepFakeDetection (DFD) | 49 usable real–fake pairs | c23, c40 |

The FF++ study covers Deepfakes, Face2Face, FaceSwap, and NeuralTextures. Here, c0 denotes the lossless dataset encoding, not necessarily footage without prior compression.

- [FaceForensics++ repository](https://github.com/ondyari/FaceForensics)
- [Dataset download instructions](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md)
- [Dataset access request](https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform)
- [Terms of use](https://kaldir.vc.in.tum.de/faceforensics/webpage/FaceForensics_TOS.pdf)

Videos and extracted face crops are not distributed with this repository. Obtain the datasets through the official access process and comply with their terms of use.

## Methodology

Videos are checked for decodability, geometry and temporal alignment. We sample 32 frames per target and use MTCNN to locate faces in the original frames. The same enlarged square crop is applied to corresponding manipulated frames and compression levels. Most descriptors use 224 × 224 crops; spectral resampling detection uses native-resolution crops to avoid introducing interpolation traces during preprocessing.

| Feature family | Method | Descriptors |
| --- | --- | ---: |
| [Wavelet](docs/wavelet_features.md) | One-level RGB Haar decomposition | 246 |
| [Spatial](docs/spatial_features.md) | Gaussian/Laplacian pyramids, Sobel gradients and edge statistics | 479 |
| [Resampling](docs/resampling_method.md) | Fourier spectral correlation and number-of-false-alarms criterion | 17 |
| [Colour](docs/colour_features.md) | Colour-space statistics, high-pass residuals and histogram distances | 392 |
| **Total** | | **1,134** |

Paired differences are aggregated by target video for statistical inference. Classification uses grouped cross-validation by official split pair. Additional experiments examine compression, cross-method transfer, temporal descriptors from eight-frame clips, and cross-dataset transfer.

See [statistical methodology](docs/statistics_methodology.md), [experiments](docs/experiments.md), and [grouped classifier evaluation](docs/combination_cv.md) for details.

## Results

- At c0, 1,462 of 4,536 feature–method tests pass BY correction under the original spectral grid rule. The median absolute effect size among supported features is 0.13.
- Extending spectral grid suppression to account for the H.264 macroblock structure reduces resampling alarms on genuine c40 crops from 32.6% to 2.0%, with a reduction in known-resize peak recovery.
- In ten held-out FF++ split pairs, the Deepfakes brightness-flicker gap decreases by 78% from c23 to c40.
- On DFD at c23, 98% of previously supported FF++ Deepfakes feature effects retain their direction and 92% meet the support criterion in the same direction, despite weak frame-classifier transfer (AUC 0.58 for the mixed-method FF++ model).

### Real versus any manipulation (FF++)

| Feature set | c0 AUC | c23 AUC | c40 AUC |
| --- | ---: | ---: | ---: |
| Frames, all four families | 0.774 | 0.636 | 0.619 |
| Frames, colour only | 0.808 | 0.585 | 0.567 |
| Frames, best single feature | 0.606 | 0.607 | 0.598 |
| Clips, static means | 0.731 | 0.641 | 0.649 |
| Clips, temporal features | 0.992 | 0.799 | 0.672 |

The combined frame model uses the revised grid rule. The temporal results may partly reflect differences in processing history; the grid adaptation was evaluated on its development sample. The results are not evidence of universal or uniquely manipulation-specific signatures.

## Setup

Requirements: Conda, Python dependencies specified in `environment.yml`, and FFmpeg/ffprobe for video processing.

```bash
git clone https://github.com/Saloni-go/Dip_Project.git
cd Dip_Project
conda env create -f environment.yml
conda activate dip-ffpp
```

Download FF++ using the official instructions and arrange the files as follows:

```text
data/FaceForensics/
├── original_sequences/youtube/<compression>/videos/<id>.mp4
└── manipulated_sequences/<method>/<compression>/videos/<target>_<source>.mp4
```

The loader accepts `raw`/`c0`, `hq`/`c23`, and `lq`/`c40`. Update dataset and output paths in the YAML configurations as needed. The default options are in [`configs/default.yaml`](configs/default.yaml).

## Running the experiments

Run commands from the repository root. For the full branch pipeline, the repository provides SLURM scripts; adapt their environment and storage settings to your cluster before submission.

### Main study

```bash
python scripts/prepare_dataset.py all --config configs/main50.yaml

CONFIG=configs/main50.yaml sbatch scripts/slurm/preprocess_faces.sbatch
CONFIG=configs/main50.yaml sbatch scripts/slurm/wavelet_analysis.sbatch
CONFIG=configs/main50.yaml sbatch scripts/slurm/spatial_analysis.sbatch
CONFIG=configs/main50.yaml sbatch scripts/slurm/resampling_analysis.sbatch
CONFIG=configs/main50.yaml sbatch scripts/slurm/colour_analysis.sbatch
CONFIG=configs/main50.yaml sbatch scripts/slurm/statistical_analysis.sbatch
```

Run each dependent stage after its preceding stage has completed. The four feature extraction jobs can run independently after face preprocessing.

### Compression and feature combination

```bash
CONFIG=configs/compression50.yaml sbatch scripts/slurm/compression_study.sbatch
CONFIG=configs/compression50_grid16.yaml sbatch scripts/slurm/grid16_fix.sbatch
CONFIG=configs/compression50.yaml sbatch scripts/slurm/combination.sbatch
```

### Temporal analysis

A smaller benchmark using six split pairs at c40 is available for local execution:

```bash
python scripts/prepare_dataset.py all --config configs/temporal_quick.yaml
python scripts/temporal_analysis.py extract --config configs/temporal_quick.yaml
python scripts/combination_analysis.py run --config configs/temporal_quick.yaml
```

For the full temporal experiment across compression levels:

```bash
CONFIG=configs/temporal_compression50.yaml sbatch scripts/slurm/temporal.sbatch
```

### Held-out brightness-flicker test

```bash
python scripts/prepare_dataset.py all --config configs/flicker_holdout.yaml
python scripts/temporal_analysis.py extract --config configs/flicker_holdout.yaml
python scripts/flicker_hypothesis.py
```

### Single-image resampling analysis

```bash
python scripts/resampling_analysis.py detect --image img.png --config configs/pilot.yaml
```

### Tests

```bash
python -m pytest -q
```

## Reports and saved results

- [Final course report](reports/final_report.pdf)
- [Research manuscript](reports/research_paper.pdf)
- [Overleaf source bundle](reports/research_paper_overleaf.zip)
- [Saved numerical results](results/)
- [Held-out brightness-flicker results](results/flicker_holdout/temporal/flicker_hypothesis.csv)
- [Pair-recovery diagnostics](results/pair_recovery/)
- [Documentation](docs/)

## Repository structure

```text
src/ffpp_dip/   Dataset preparation, feature extraction and evaluation
scripts/        Experiment entry points and SLURM jobs
configs/        Study configurations and dataset split lists
docs/           Method definitions and documentation
reports/        Reports, figures and manuscript source bundle
results/        Saved experimental results
tests/          Automated tests
```

## Citation

```bibtex
@misc{goyal2026classicaldip,
  title  = {Classical Digital Image Processing for Analysing Facial Deepfake Artifacts},
  author = {Goyal, Saloni and De, Nilanjana and K, Shravani},
  year   = {2026},
  note   = {CS7.404 Digital Image Processing course project, IIIT Hyderabad},
  url    = {https://github.com/Saloni-go/Dip_Project}
}
```
