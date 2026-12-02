# Classical DIP analysis of facial deepfake artifacts (FaceForensics++)

CS7.404 Digital Image Processing project - Saloni Goyal, Nilanjana De, Shravani K.

We measure **low-level image properties** (wavelet sub-bands, Laplacian/gradient
residuals, resampling traces, colour residuals) of real vs. manipulated faces in
FaceForensics++ (FF++). The main analysis does **not** train a deepfake classifier; one
follow-up experiment (Section II.13) fits simple cross-validated models only to measure how much
information the four feature families carry together.

The [final report](reports/final_report.pdf) documents the 10-target pilot, 50-target main and compression
studies, codec-grid correction, feature redundancy, grouped classification, temporal analysis, DFD transfer,
and the pair-recovery follow-up. The [single-column ACM manuscript](reports/research_paper.pdf) includes
the figures and full result tables. The [Overleaf bundle](reports/research_paper_overleaf.zip) uses `main.tex`.

## Where things live (IIIT ADA)

| What | Path |
|---|---|
| Code, configs, reports, logs | `~/Dip_Project` (this repo) |
| Dataset (read-only after download) | `data/` -> `/share1/saloni.goyal/dip_ffpp/data` |
| Numerical outputs (CSV / Parquet / JSON) | `outputs/` -> `/share1/saloni.goyal/dip_ffpp/outputs` |
| Plots / figures | `visualizations/` -> `/share1/saloni.goyal/dip_ffpp/visualizations` |
| Conda env | `~/miniforge3/envs/dip-ffpp` (spec: `environment.yml`) |

`/share1` has a **3000-file soft quota** (3200 hard, no grace period): never write one image per frame; features go
into a few chunked Parquet/NPZ files. Every pipeline run logs free space and the
file-count quota (`ffpp_dip.utils.storage`). Check `quota -s` before large new outputs: when the quota is full,
a job's copy-back to `/share1` fails (the job directory is then kept on the node's scratch and its path printed);
`STORE_OUT=$HOME/<dir>` sends results elsewhere.

```
src/ffpp_dip/
  config.py            YAML loading, defaults, validation
  pipeline.py          inspect -> metadata -> manifest orchestration
  synthetic.py         synthetic FF++-like trees (frames carry their index as a barcode)
  dataset/layout.py    directory conventions + compression aliases
  dataset/naming.py    <id>.mp4 / <target>_<source>.mp4 parsing
  dataset/splits.py    official train/val/test pairs -> expected names
  dataset/inventory.py scan tree -> files / pairs / issues tables
  dataset/pairing.py   add metadata to pairs, re-check validity
  dataset/alignment.py temporal alignment checks and DFD frame maps
  dataset/recovery.py  validate crop and timing offsets for excluded FF++ pairs
  video/meta.py        ffprobe + OpenCV metadata, decodability, resumable cache
  video/reader.py      streaming frame access (grab/retrieve, no seeking)
  sampling/sampler.py  deterministic uniform frame indices
  sampling/manifest.py frame manifest (same indices for original + all fakes)
  faces/               MTCNN detection, shared crop windows, crop store
  wavelet/ spatial/ resampling/ colour/   the four analysis branches (features, comparison, plots)
  analysis/runner.py   chunked, restartable feature extraction shared by the branches
  stats/ evaluation/   paired statistics, video-level inference, multiple testing, interpretation
  experiments/         cross-method, compression and decoding experiments
  combination/         families combined: cross-fitted models within / across compression levels
  combination_cv/      independent repeated grouped CV, permutation nulls and model transfer
  compression_cv/      within-level and mixed-level evaluation with the repeated-CV design
  temporal/            clips of consecutive frames, one face window per clip, frame-to-frame features
  utils/               atomic writes, logging, storage/quota monitoring
  viz/                 shared figure style
scripts/
  prepare_dataset.py   CLI: inspect | metadata | manifest | all
  preprocess_faces.py, {wavelet,spatial,resampling,colour}_analysis.py, statistical_analysis.py,
  experiments.py, combination_analysis.py, combination_cv.py, compression_cv.py,
  cross_dataset.py, independent_findings.py, audit_pair_recovery.py, validate_resampling_vs_reference.py
  slurm/*.sbatch       one job per step; submit_chain.sh runs a whole study
configs/               pilot, main50, compression, grid16, grouped CV, temporal, and DFD studies
                       default.yaml (options), synthetic*.yaml, and official FF++ split lists
docs/                  per-branch definitions, statistics methodology, experiments; examples/ tables
reports/               Markdown report, single-column ACM manuscript, figures and Overleaf bundle
results/               saved study tables and pair-recovery diagnostics
tests/                 pytest suite (synthetic videos and tables, auto-cleaned)
```

## FF++ conventions used (verified against the official repo)

Source: `github.com/ondyari/FaceForensics` - `dataset/README.md`,
`dataset/extract_compressed_videos.py`, `dataset/splits/*.json` (checked 2026-11-07).

```
<root>/original_sequences/youtube/<comp>/videos/<id>.mp4                  id = 000..999
<root>/manipulated_sequences/<Method>/<comp>/videos/<target>_<source>.mp4
<comp>: c0 is "raw" for the download script (README says "c0/raw"); c23 ~ hq; c40 ~ lq
```

Both spellings of each compression directory are accepted; the actual one is
confirmed on the pilot download (`multiple_compression_dirs` is reported if both exist).
Methods analysed: Deepfakes, Face2Face, FaceSwap, NeuralTextures. FaceShifter /
DeepFakeDetection directories, if present, are listed as `ignored_directory`.

### Pairing assumptions

1. `XXX_YYY.mp4` = target `XXX`, source `YYY` (README: "`<target sequence>_<source sequence>`").
2. All four methods keep the target video's background, pose and timing, so the
   **pixel-aligned real counterpart of `XXX_YYY` is `original/XXX`**, at the same compression.
3. Official splits list pairs `[a, b]`, meaning videos `a_b` and `b_a` exist; they define
   the expected source for every target (mismatch -> `unexpected_source` warning).
4. Equal frame counts are **not assumed**: differences are flagged
   (`frame_count_mismatch`) and sampling uses only the common frame range.
5. A pair is usable only if both files exist once, decode, and have identical resolution.

## Outputs of the preparation pipeline

All under `outputs.dir` (default `outputs/prep/`); 11 files total, written atomically.

| File | Content |
|---|---|
| `inventory/files.csv` | every entry in a `videos/` dir: ids, rel_path, size, status (`ok`, `duplicate`, `empty_file`, `unexpected_file`, `unexpected_name`, `self_pair`, `not_in_subset`) |
| `inventory/pairs.csv` | one row per (compression, method, target): original + manipulated path, `pair_status`, `usable`, `flags`, split |
| `inventory/issues.csv` | `missing_directory`, `missing_original`, `missing_manipulated`, `orphan_manipulated`, `duplicate_id`, `unexpected_*`, ... with severity |
| `metadata/video_metadata.csv` | fps, n_frames (+ source: decoded / ffprobe / header), width, height, duration, codec, pix_fmt, bit_rate, readable, error |
| `metadata/probe_cache.jsonl` | append-only probe cache (resume after interruption) |
| `metadata/pairs_annotated.csv` | pairs + both videos' metadata; `undecodable_*`, `resolution_mismatch`; `frame_count_diff`, `n_frames_common` |
| `sampling/frame_manifest.parquet` (+ `.csv`) | one row per sampled frame: `sample_id`, `match_key`, target/source id, role, method, compression, rel_path, `frame_index`, `timestamp_s`, fps, size, codec, frame counts, split |
| `sampling/sampling_groups.csv` | per target: videos involved, common frame count, chosen indices |
| `*/summary.json`, `sampling/manifest_meta.json` | counts, config snapshot, git commit, SLURM job id, manifest content hash |

Examples generated from the synthetic tree: [`docs/examples/`](docs/examples/).

### Frame sampling (reproducible and fair)

* Per **target id**, the original and every usable manipulated video (all methods, and
  all compressions when `align_across_compressions: true`) get **identical frame indices**.
* Indices: the common range `[margin, n_common - margin)` is split into `n_frames` equal
  integer bins; the bin centre is taken (or, with `jitter: true`, one frame per bin drawn
  from a RNG seeded by `sha256(seed | target_id)`).
* `match_key = <compression>/<target>/<frame_index>` joins a real frame with its fakes.
* Frames are read by streaming (`grab()` + `retrieve()` only for wanted indices) - no
  whole-video loading, no seeking, no images written to disk.

```python
from ffpp_dip.utils.io import read_table
from ffpp_dip.video.reader import iter_manifest_frames
manifest = read_table("outputs/prep/sampling/frame_manifest.parquet")
for row, frame_bgr in iter_manifest_frames(manifest, "data/FaceForensics"):
    ...  # later: face crop + feature extraction, results appended to chunked Parquet
```

## Face preprocessing (common to all analysis branches)

Reference procedure (Marini et al., 2026): sampled frame -> **MTCNN** -> box enlarged **x1.3**
-> **square** crop -> resize **224x224**. Implemented in `src/ffpp_dip/faces/`.

* **Pair consistency** (`faces.box_source: original`, default): the face is detected on the
  *original* frame and the identical crop window is applied to every manipulated frame with
  the same `match_key`, giving pixel-aligned real/fake crops. Fakes are still detected for QA
  (`self_det_prob`, `self_iou_with_crop_source`). `box_source: self` reproduces per-image detection.
* **Boundaries** (`boundary: shift`): the square keeps its size and slides inside the frame
  (shrunk only if larger than the frame). No zero padding, so no artificial edges enter the
  gradient/frequency statistics. Flags `crop_shifted / crop_shrunk / crop_padded` per crop.
* **Resize**: `INTER_AREA` when shrinking (anti-aliased), `INTER_CUBIC` when enlarging; the
  method and scale factor are stored per crop. Crops are **RGB** uint8.
* **Nothing is dropped**: every manifest frame gets a row with `status` in
  `ok | no_face | no_reference_box | read_error`; see `failed_detections.csv`.
* Native-resolution crops can be re-cut from `crop_x0..crop_y1` + `rel_path` + `frame_index`
  (useful for the resampling branch, where the 224 resize itself would add resampling traces).

Outputs (`<outputs.dir>/faces/`): `shards/shard_XXXXX.npy` (memory-mappable `[N,224,224,3]`),
`shards/shard_XXXXX.parquet`, `faces.parquet` (index: frame dims, face box, prob, enlarged
square, crop coords, flags, shard/row), `failed_detections.csv`, `pair_consistency.csv`,
`summary.json`; QA sheets in `faces.visualization_dir` (`crop_samples.png`, `failed_detections.png`).

```python
from ffpp_dip.faces.store import FaceCropStore
store = FaceCropStore("outputs/pilot/faces")
pairs = store.pairs("Deepfakes")                      # real/fake rows with both crops present
real = store.get(pairs["sample_id_real"][:8])         # (8, 224, 224, 3) uint8 RGB
for row, crop in store.iter_crops():                  # streams shard by shard (mmap)
    ...
```

```bash
CONFIG=configs/pilot.yaml sbatch scripts/slurm/preprocess_faces.sbatch     # run + QA sheets
DETECTOR=color_blob sbatch scripts/slurm/faces_synthetic_demo.sbatch       # dummy data, no torch
DETECTOR=mtcnn      sbatch scripts/slurm/faces_synthetic_demo.sbatch       # real face clip
```

## Analysis branch 1 - frequency domain (Haar wavelets)

Marini et al. decomposition (one-level 2D Haar DWT per RGB channel -> 12 sub-bands of
112x112), summarised by explicit statistics instead of a ResNet-50 classifier. Definitions,
band naming and comparison statistics: [`docs/wavelet_features.md`](docs/wavelet_features.md).
Code: `src/ffpp_dip/wavelet/` on top of the shared `analysis/runner.py` (chunked, restartable,
same crops for every branch), `stats/` (pairing by `match_key`, effect sizes, FDR) and `viz/style.py`.

```bash
CONFIG=configs/pilot.yaml sbatch scripts/slurm/wavelet_analysis.sbatch          # extract -> compare -> plot
STEP=compare CONFIG=configs/pilot.yaml sbatch scripts/slurm/wavelet_analysis.sbatch
```

## Analysis branch 2 - spatial domain (Laplacian pyramid, gradients)

Classical components of MLPN (Zhang et al., 2025) only: five-scale Laplacian pyramid residuals
plus Sobel gradient magnitude/orientation and Laplacian response at every Gaussian level,
summarised per scale and compared between matched real and fake crops. No XceptionNet, no
localisation network, no classifier. Definitions: [`docs/spatial_features.md`](docs/spatial_features.md).

```bash
CONFIG=configs/pilot.yaml sbatch scripts/slurm/spatial_analysis.sbatch          # extract -> compare -> plot
```

## Analysis branch 3 - resampling artifacts (spectral correlation + NFA)

Li et al. (2025): content suppression (rank transform / TV residual) -> DFT -> correlations of
non-overlapping spectral patches at every distance -> local-maximum counts -> binomial NFA ->
JPEG-distance suppression -> bidirectional cross validation. Applied to **native-resolution** crop
windows (the 224 resize is itself a resampling; the 224 crops serve as a positive control).
Paper-to-code map, parameters and every ambiguity: [`docs/resampling_method.md`](docs/resampling_method.md).

```bash
CONFIG=configs/pilot.yaml sbatch scripts/slurm/resampling_analysis.sbatch
python scripts/resampling_analysis.py detect --image img.png --config configs/pilot.yaml   # one image
```

**Fix for H.264 video (2026-12-02, report Section II.14).** The paper's JPEG rule suppresses the 8x8 grid
distances k N/8; FF++ videos also carry the 16x16 H.264 macroblock grid, whose odd multiples of N/16 caused
most detections on real, Deepfakes, Face2Face and FaceSwap crops (Section II.10). The fix (`jpeg_block: 16`)
is run as a separate setting next to the original results, which stay unchanged:

```bash
STORE_OUT=$HOME/dip_ffpp_results CONFIG=configs/main50_grid16.yaml        sbatch scripts/slurm/grid16_fix.sbatch
STORE_OUT=$HOME/dip_ffpp_results CONFIG=configs/compression50_grid16.yaml sbatch scripts/slurm/grid16_fix.sbatch
python scripts/grid16_comparison.py --study main50 --new-root ~/dip_ffpp_results/outputs/main50 --out <dir>
```

Configs can inherit (`base: configs/main50.yaml`); `branch_dirs`, `evaluation.dir_name` and
`combination.dir_name` redirect outputs. The fix's results live in `~/dip_ffpp_results` on ADA (home2),
because `/share1` is near its 3000-file quota.

## Analysis branch 4 - colour (luminance / chrominance, high-pass residuals)

Talib et al. (2025) colour extraction with OpenCV (YCbCr, LAB, HSV; chroma {Cb, Cr, a, b, H, S},
luma {Y, L, V}) and their high-pass kernel [[0,-1,0],[-1,4,-1],[0,-1,0]], summarised by statistics and
histogram distances instead of DenseNet; luminance and chrominance are analysed as separate families.
Conventions and definitions: [`docs/colour_features.md`](docs/colour_features.md).

```bash
CONFIG=configs/pilot.yaml sbatch scripts/slurm/colour_analysis.sbatch
```

## Integrated statistical evaluation

`src/ffpp_dip/evaluation/` reads the four branch `features.parquet` files, builds a common long
table (one row per crop x feature, with video, pair and frame identities), computes descriptive
statistics, and compares real vs each manipulation **at the video-pair level** (exact sign-flip
permutation test, cluster bootstrap CIs, ICC/design effect; frame-level naive tests only for reference),
with BH/BY/Holm corrections, method and compression heterogeneity, rule-based interpretation labels,
and plots generated from saved results. Methodology and limitations: [`docs/statistics_methodology.md`](docs/statistics_methodology.md).

```bash
CONFIG=configs/pilot.yaml sbatch scripts/slurm/statistical_analysis.sbatch      # integrate -> analyze -> plot
```

## Cross-manipulation, compression and decoding experiments

`src/ffpp_dip/experiments/` reads the evaluation run and the integrated feature tables:
commonality of effects across the four methods and direct method-vs-method tests (works on the c0
pilot); compression shift / concordance / signal retention / stability classes for c0 vs c23 / c40
(only when those copies have been downloaded manually - nothing is fetched automatically); and a
decoding investigation (frame types, keyframes, timestamp rounding, frame alignment between copies,
optional explicit I-frame manifest). Controls and a limitations ledger record every mismatch.
Details: [`docs/experiments.md`](docs/experiments.md).

```bash
STEP=cross_method CONFIG=configs/pilot.yaml sbatch scripts/slurm/experiments.sbatch
CONFIG=configs/compression_study.yaml sbatch scripts/slurm/compression_study.sbatch   # after manual c23/c40 download
```

## Combination of the feature families (within and across compression levels)

`src/ffpp_dip/combination/` asks whether individually weak features become informative together. It joins
the four branch feature tables (1,120 features after dropping constant columns) and fits, per task (real vs
each method, and real vs any fake): L2 logistic regression on each family alone, on all families and on
all-but-one family; gradient boosting and the best single feature (selected inside the training folds) on all
features. Evaluation is **cross-fitted with folds made of whole official split pairs** {a, b} - the fake
`a_b` shows b's face, so grouping by target alone would leak identities - shared by every task and level,
so training on c0 and testing on c23 / c40 (cross-compression transfer) is leak-free too. Reported: frame,
video and paired AUC (mean +- SD over 3 repeats of 5-fold CV; 95% cluster-bootstrap intervals over split
pairs), a label-permutation null (video labels shuffled within split pairs), and standardised coefficients.
Options: `combination:` in `configs/default.yaml`. Outputs: `<outputs.dir>/combination/` (`headline.csv`,
`metrics.csv`, `null_summary.csv`, `importance.csv`, ...); figures in `combination.plots.dir`.
Needs scikit-learn (`pip install --no-deps scikit-learn==1.5.2 joblib==1.4.2 threadpoolctl==3.5.0` into
`dip-ffpp`; the conda solver is killed on the login node). Results: report Section II.13.

```bash
CONFIG=configs/compression50.yaml sbatch scripts/slurm/combination.sbatch            # ~40 min on 16-22 CPUs
STEP=plot CONFIG=configs/compression50.yaml sbatch scripts/slurm/combination.sbatch  # figures only
```

## Feature-combination study, repeated-CV variant (`combination_cv`; beyond the original scope)

A second, independent implementation of the II.13 question on the main study only (c0): L2 logistic regression
and gradient boosting, CV grouped by official split pair and repeated over seeds (mean +- SD), label-permutation
null, in-fold single best feature, leave-one-family-out, cross-method transfer and paired AUC. Separate package
(`src/ffpp_dip/combination_cv/`), config, outputs (`outputs/main50/combination_cv/`) and report section (II.17);
it does not touch the II.13 pipeline (`src/ffpp_dip/combination/`). Details: [`docs/combination_cv.md`](docs/combination_cv.md).

```bash
python3 -m venv ~/venvs/combcv && ~/venvs/combcv/bin/pip install -r requirements-combination_cv.txt   # once; no conda
mkdir -p logs && sbatch scripts/slurm/combination_cv.sbatch   # FEATURES=/path/to/main50 if the features are elsewhere
```

## Running on ADA (always via SLURM, from the repo root)

```bash
ssh <iiit-username>@ada-gw2.iiit.ac.in
cd ~/Dip_Project

# tests (synthetic videos in node-local /tmp, deleted afterwards)
sbatch scripts/slurm/run_tests.sbatch

# synthetic end-to-end demo -> refreshes docs/examples/*.csv
sbatch scripts/slurm/synthetic_demo.sbatch

# real dataset (after download): all steps, or one step / another config
sbatch scripts/slurm/prepare_dataset.sbatch
STEP=inspect  CONFIG=configs/pilot.yaml sbatch scripts/slurm/prepare_dataset.sbatch
STEP=metadata CONFIG=configs/pilot.yaml sbatch scripts/slurm/prepare_dataset.sbatch

squeue -u $USER                      # job state
tail -f logs/ffpp-prep_<jobid>.out   # live log incl. tqdm progress ("probe videos: 37%|...")
```

* Job stdout/stderr: `logs/<job-name>_<jobid>.out`; per-run log: `logs/prepare_<step>_<time>_job<id>.log`.
* Resources: `--account=research --partition=u22`; CPU only. Metadata probing
  parallelises over `$SLURM_CPUS_PER_TASK` workers (1 on the login node).
* **Restart:** re-submit the same command. `inspect`/`manifest` are cheap and deterministic;
  `metadata` skips every video already in `probe_cache.jsonl` (a half-written last line is ignored).
* CLI overrides: `--root`, `--out`, `--log-dir`, `--workers`, `--decode-check {none,first,full}`.
* Storage staging (`scripts/slurm/_env.sh`): compute nodes cannot see `/share1`, so each job copies its study
  to node-local scratch and syncs results back. `STAGE_DATA=0` skips the video data, `OUT_ONLY=<subdir>` syncs
  back one output subdirectory only, `STORE_OUT=<dir>` sends results somewhere other than `/share1`. If a sync
  fails, the scratch job directory is kept and its path printed.
* Use `ada-gw2.iiit.ac.in` or `ada-gw1.iiit.ac.in` in the local SSH alias. The previous
  `ada.iiit.ac.in` login host has been retired.
* Before submitting jobs, run `git fetch origin` and `git status --short --branch` inside `~/Dip_Project`.
  A clean, behind-only checkout can use `git merge --ff-only origin/main`. For divergent history, use a
  separate checkout of `origin/main` and keep the existing checkout and its output links available.

## Configuration

See `configs/default.yaml` (commented). Key options: `dataset.compressions`,
`dataset.methods`, `dataset.expected_pairs` (`splits` | `none` | explicit list),
`dataset.id_subset` (pilot ids), `metadata.decode_check`, `sampling.n_frames`,
`sampling.margin_frames`, `sampling.jitter`, `sampling.seed`.

## Tests

The current suite contains 143 tests. Run it locally with `python -m pytest -q` or on ADA with
`sbatch scripts/slurm/run_tests.sbatch`. The data-preparation
tests build a synthetic FF++ tree with: valid pairs, a missing original (orphan fake), missing fakes, a missing
method directory, a duplicate target id, random-bytes / truncated / empty videos, a frame-count mismatch
(40 vs 36), a resolution mismatch, unexpected files and names. Each synthetic frame encodes its own index, so
the tests verify that every manifest row decodes to exactly the requested frame for both the original and the
manipulated video. Further tests cover alignment, face crops, each analysis branch, the statistics,
the experiments, grouped combination and compression CV, pair recovery, temporal extraction, and DFD
frame mapping and transfer. New recovery and cross-dataset tests cover crop and end-offset validation,
same-compression feature replication, and fitting transfer models with source data only.

## Independent findings (report Section II.15)

`src/ffpp_dip/evaluation/independence.py` + `scripts/independent_findings.py`: for each method and level, the
supported features' matched-frame differences (fake - own original) are correlated (Spearman) and summarised as
clusters (average linkage on 1 - |rho|, cut at |rho| 0.5 / 0.7 / 0.8 / 0.9; representative = largest |d_av|)
and as an effective number of independent tests (Galwey 2009). `--unit video` repeats it on per-video means.
At c0, the original 1,771 supported feature-method tests correspond to 765 clusters and 414 effective
dimensions. After the grid correction, 1,742 correspond to 745 frame-level clusters or 538 video-level
clusters at |rho| >= 0.8 and 401 effective dimensions at frame level.

```bash
python scripts/independent_findings.py --effects <evaluation run>/effects.parquet \
  --branch wavelet=<dir> --branch spatial=<dir> --branch resampling=<dir> --branch colour=<dir> --out <dir>
```

## Temporal analysis (report Section II.16)

`src/ffpp_dip/temporal/`: per video, 8 clips of 8 consecutive frames at identical indices in the original and its
fakes (same usable pairs as main50); ONE crop window per clip, detected with MTCNN on the original's middle frame
(and, with `temporal.box_reference: c0`, reused at c23 / c40), so there is no box jitter. Features per clip on the
224 crops (YCrCb; face core and a control ring around the face): frame differences, second differences, change of
the high-pass residual (texture flicker), residual after Farneback motion compensation, flow magnitude /
smoothness, and SD / lag-1 change of 11 per-frame statistics (family `temporal`, `tp_*`); clip means of the same
statistics as a static reference (family `tstatic`, `ts_*`). Statistics and combination as for the other families.
Result: chroma-texture flicker in the face for all four methods (d_av 1.9-2.5 at c0), clip AUC 0.98-0.99 at c0;
mostly removed by c23 / c40 except the Deepfakes brightness flicker.

```bash
STORE_OUT=$HOME/dip_ffpp_results CONFIG=configs/temporal_pilot.yaml           sbatch scripts/slurm/temporal.sbatch  # 10 ids
STORE_OUT=$HOME/dip_ffpp_results CONFIG=configs/temporal50.yaml               sbatch scripts/slurm/temporal.sbatch  # ~5 min
STORE_OUT=$HOME/dip_ffpp_results CONFIG=configs/temporal_compression50.yaml   sbatch scripts/slurm/temporal.sbatch  # c0/c23/c40
python scripts/temporal_summary.py --eval <evaluation_temporal*/runs/<run>> --comb <combination_temporal*> --out <dir>
python scripts/temporal_flicker_figure.py --temporal-dir <outputs/main50/temporal50> --root data/FaceForensics \
    --out reports/figures/main50/temporal_flicker.png   # one clip, real vs fakes, fixed selection rule
```

### Quick temporal benchmark

`configs/temporal_quick.yaml` uses six official FF++ split pairs, Deepfakes and `c40`. It extracts three
eight-frame clips per video. Each clip gets a fixed face crop from its own video in one decode pass.
The benchmark compares temporal features with static features from the same clips using grouped folds and
fixed-regularization logistic regression. The first pass uses one repeat and 100 bootstrap draws.

Run these commands from the repo root with the selected originals and Deepfakes files under `data/FaceForensics`.

```bash
python scripts/prepare_dataset.py all --config configs/temporal_quick.yaml
python scripts/temporal_analysis.py extract --config configs/temporal_quick.yaml
python scripts/combination_analysis.py run --config configs/temporal_quick.yaml
```

Read video AUC in `outputs/temporal_quick/combination/headline.csv` and extraction timing and crop counts in
`outputs/temporal_quick/temporal/summary.json`. For a larger run, expand `dataset.id_subset` in whole split pairs
and use a separate output directory. `--workers` controls extraction parallelism.

### Local video interface

After the quick benchmark has extracted features, start the demo from the same Python environment.

```bash
python scripts/video_demo.py
```

Open [Deepfake Check](http://127.0.0.1:8765) and choose an MP4. The demo fits the quick static baseline once
at startup, scores up to three face clips, and reports their mean score and an experimental verdict. Scores
between 0.45 and 0.55 give an inconclusive verdict. Each upload is removed after analysis.

### Held-out brightness-flicker test

`configs/flicker_holdout.yaml` selects ten official FF++ test split pairs outside the original 50-target study.
For Deepfakes and their matched originals, it uses the same frame indices and face crop at c23 and c40.
The measurement is the mean absolute change in mean face-core luminance between consecutive frames.
The two comparisons test the fake-minus-original gap at c40 and the reduction of that gap from c23 to c40.
The script averages clips per target and targets per split pair, then applies a split-pair sign-flip test
with Holm correction across the two comparisons.

```bash
python scripts/prepare_dataset.py all --config configs/flicker_holdout.yaml
python scripts/temporal_analysis.py extract --config configs/flicker_holdout.yaml
python scripts/flicker_hypothesis.py
```

The run writes `outputs/flicker_holdout/temporal/flicker_hypothesis.csv`. The
[held-out results](results/flicker_holdout/temporal/flicker_hypothesis.csv) and
[brightness-flicker figure](reports/figures/flicker_holdout/brightness_flicker_gap.png) are available in this repository.

### Controlled I-frame codec pilot

`scripts/iframe_codec_pilot.py` uses the first 96 frames of matching c0 originals and Deepfakes videos.
It encodes each source in all-intra and inter-frame modes at the same nominal QP, verifies the sampled frame
types and presentation timestamps, and measures how far two face features drift from c0. It needs FFmpeg
with libx264 and the existing face-analysis environment.

```bash
python scripts/iframe_codec_pilot.py --pair 585 599 --pair 469 481 --pair 183 253 \
  --pair 672 720 --pair 866 878 --pair 339 392
```

The command expects the c0 originals and Deepfakes files under `data/FaceForensics`. Pass
`--original-root` and `--fake-root` if the c0 inputs are somewhere else. Results are in
`outputs/iframe_codec_pilot/summary.csv`. The [six-pair result](results/iframe_codec_pilot/summary.csv)
is included in the repository.

## Cross-dataset validation (report Section II.19)

Second dataset: Google/Jigsaw **DeepFakeDetection (DFD)**, distributed with FF++ (same access, same raw / c23 /
c40 encodings) but with other people (28 actors), scenes, cameras (1080p, 24 fps) and generator. 50 pairs
(25 actors x 2 scenes, one fake per original, fixed seed), c23 and c40, renamed to the FF++ scheme by
`scripts/prepare_dfd.py` (`data/DFD/dfd_mapping.csv` keeps the DFD names; the two videos of an actor form a
split pair, `configs/dfd_splits/`). Data and outputs in `~/dip_dfd` on ADA (/share1 file quota).

DFD fakes are **not index-aligned**: shorter than the original, pair-specific start, and they skip frames. With
`dataset.frame_map.enabled` (used only by `configs/dfd50.yaml`) every fake frame k is matched to the original frame
j(k) with the highest PSNR (both videos decoded, grey 192 x 108), accepted with PSNR >= 30 dB, a margin >= 0.5 dB
over matches more than 2 frames away and a locally smooth mapping; the manifest samples matched fake frames and
reads the original at j(k) (`match_key` / `match_frame` carry k, so crop windows follow the mapping). Outputs:
`metadata/frame_map.parquet`, `frame_map_summary.csv`. 98% of fake frames matched; 1 pair (fake of 29 frames)
excluded -> 49 pairs.

`scripts/cross_dataset.py` (job `scripts/slurm/cross_dataset.sbatch`) compares the studies: replication of the
single-feature effects (FF++ method x level vs DFD, sign agreement, also-supported share, Spearman of d_av), and
transfer of models fitted on all of one dataset and scored on the other (logistic regression, all features or per
family, best single feature; frame / video / paired AUC with cluster-bootstrap CIs). Result: 98% of FF++ Deepfakes
c23 differences have the same sign on DFD (92% also supported), but models transfer only weakly (AUC 0.51-0.58
vs 0.62 within DFD); paired AUC 0.72-0.75 - the change is shared, the baseline is dataset-specific.

Temporal analysis on DFD (`configs/dfd_temporal.yaml`, c23 / c40): clips only where the 8 fake frames map to 8
consecutive original frames (`temporal/extract.py`, `aligned_clip_starts`). The FF++ flicker of Deepfakes /
FaceSwap does not recur (DFD fakes are too smooth instead); clip models transfer better than frame models (FF++
Deepfakes -> DFD AUC 0.70, DFD -> FF++ Deepfakes 0.84). Raw DFD (`configs/dfd_temporal_raw.yaml`,
`scripts/slurm/dfd_temporal_chain.sh`, 20 pairs on /share1) is prepared but was not downloadable at a usable speed.

```bash
python scripts/prepare_dfd.py --out ~/dip_dfd/data/DFD --comps c23 c40     # login node, ~0.85 GB
bash scripts/slurm/dfd_chain.sh                                            # validate -> ... -> cross_dataset
SKIP_VALIDATE=1 bash scripts/slurm/dfd_chain.sh                            # resume after validation
STORE=$HOME/dip_dfd CONFIG=configs/dfd_temporal.yaml sbatch scripts/slurm/temporal.sbatch      # temporal, c23/c40
FFPP_SET=temporal_comp CONFIG=configs/dfd_temporal.yaml sbatch scripts/slurm/cross_dataset.sbatch
```
(The validation job exits 1 when any pair is unusable - here the 29-frame fake - while still writing everything
the next steps need; hence `SKIP_VALIDATE`.)

## Data and results

- `results/` (in this repo): the small result tables of the three Part II studies (`main50`, `compression50`,
  `dfd50`; CSV / JSON, 37 MB) - every number in the report comes from these. See `results/README.md`.
- Google Drive: the full outputs as tar archives (features, statistics, models, visualizations; 3.9 GB) with a
  README and SHA-256 checksums, in Saloni Goyal's Drive under `DIP/Dip_Project outputs (2026-12-02)` (private;
  ask for access). Uploaded from ADA with `rclone copy ~/drive_export "gdrive:DIP/Dip_Project outputs (2026-12-02)"`
  (archives built per study with `tar --exclude="*/faces/*"`).
- Not shared: the videos and the face crops (derived from FF++ / DFD, whose terms of use forbid redistribution).
  Both are re-created exactly by the pipeline from the official download.

## Excluded-pair recovery (report Section II.22)

The same 18 targets account for all 36 Face2Face and NeuralTextures exclusions. The audit validates a
common-width crop and constant time offset using held-out frames. It recovers unique mappings for 34 pairs
at c23 and 30 at c40. A 48-frame c0 pilot validates all four pairs from two targets. Main-study effects and
models continue to use the original 164 pairs. The [recovery tables](results/pair_recovery/) record crop
coordinates, valid frame ranges, held-out diagnostics, and ambiguous mappings.

```bash
python scripts/audit_pair_recovery.py --root data/FaceForensics --compression c23 \
  --out outputs/pair_recovery/c23.csv
python reports/assemble_final.py
```

## Dataset

This project uses the **FaceForensics++ (FF++)** dataset for classical image-processing analysis of real and manipulated face videos.

### Official dataset links

- [FaceForensics++ official GitHub repository](https://github.com/ondyari/FaceForensics)
- [Official dataset download instructions](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md)
- [FF++ access request form](https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform)
- [FaceForensics terms of use](https://kaldir.vc.in.tum.de/faceforensics/webpage/FaceForensics_TOS.pdf)
- [FaceForensics++ paper](https://arxiv.org/abs/1901.08971)
- [Official benchmark page](http://kaldir.vc.in.tum.de/faceforensics_benchmark/)

### Access and local setup

FaceForensics++ requires approval through the official access form. After approval, the authors provide an official download script.

Do **not** upload FF++ videos, extracted frames, masks, or models to this GitHub repository. The dataset remains local and is excluded through `.gitignore`.

Expected local dataset layout:

```text
data/
└── FaceForensics/
    ├── original_sequences/
    │   └── youtube/
    │       ├── raw/
    │       ├── c23/
    │       └── c40/
    └── manipulated_sequences/
        ├── Deepfakes/
        ├── Face2Face/
        ├── FaceSwap/
        └── NeuralTextures/
