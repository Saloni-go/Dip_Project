# Classical DIP analysis of facial deepfake artifacts (FaceForensics++)

CS7.404 Digital Image Processing project - Saloni Goyal, Nilanjana De, Shravani K.

We measure **low-level image properties** (wavelet sub-bands, Laplacian/gradient
residuals, resampling traces, colour residuals) of real vs. manipulated faces in
FaceForensics++ (FF++). The analysis does **not** train a deepfake classifier.

> **Status (2026-11-08): complete.** Final report: [reports/final_report.pdf](reports/final_report.pdf) (Part I pilot,
> 10 ids; Part II main study, 50 ids, with compression study c0/c23/c40). Pilot report kept as
> [reports/pilot_report.pdf](reports/pilot_report.pdf). Outputs: /share1/saloni.goyal/dip_ffpp/{outputs,visualizations}/.

## Where things live (IIIT ADA)

| What | Path |
|---|---|
| Code, configs, reports, logs | `~/Dip_Project` (this repo) |
| Dataset (read-only after download) | `data/` -> `/share1/saloni.goyal/dip_ffpp/data` |
| Numerical outputs (CSV / Parquet / JSON) | `outputs/` -> `/share1/saloni.goyal/dip_ffpp/outputs` |
| Plots / figures | `visualizations/` -> `/share1/saloni.goyal/dip_ffpp/visualizations` |
| Conda env | `~/miniforge3/envs/dip-ffpp` (spec: `environment.yml`) |

`/share1` has a **~3000 file quota**: never write one image per frame; features go
into a few chunked Parquet/NPZ files. Every pipeline run logs free space and the
file-count quota (`ffpp_dip.utils.storage`).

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
  video/meta.py        ffprobe + OpenCV metadata, decodability, resumable cache
  video/reader.py      streaming frame access (grab/retrieve, no seeking)
  sampling/sampler.py  deterministic uniform frame indices
  sampling/manifest.py frame manifest (same indices for original + all fakes)
  utils/               atomic writes, logging, storage/quota monitoring
scripts/
  prepare_dataset.py   CLI: inspect | metadata | manifest | all
  make_synthetic_dataset.py
  slurm/*.sbatch       run_tests, prepare_dataset, synthetic_demo
configs/               default.yaml, pilot.yaml, synthetic.yaml, ffpp_splits/ (official)
docs/examples/         sample output tables produced from the synthetic tree
tests/                 pytest suite (synthetic videos, auto-cleaned)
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

## Feature-combination study (classifier; beyond the original scope)

Do weak features become useful when combined? L2 logistic regression and gradient boosting on the existing
main-study crop features, CV grouped by official split pair, repeated over seeds, with a label-permutation null,
leave-one-family-out and cross-method transfer. Report Section II.13. Details: [`docs/combination.md`](docs/combination.md).

```bash
sbatch scripts/slurm/combination.sbatch
```

## Running on ADA (always via SLURM, from the repo root)

```bash
ssh ada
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

## Configuration

See `configs/default.yaml` (commented). Key options: `dataset.compressions`,
`dataset.methods`, `dataset.expected_pairs` (`splits` | `none` | explicit list),
`dataset.id_subset` (pilot ids), `metadata.decode_check`, `sampling.n_frames`,
`sampling.margin_frames`, `sampling.jitter`, `sampling.seed`.

## Tests

`tests/` (pytest, 36 tests) build a synthetic FF++ tree with: valid pairs, a missing
original (orphan fake), missing fakes, a missing method directory, a duplicate target id,
random-bytes / truncated / empty videos, a frame-count mismatch (40 vs 36), a resolution
mismatch, unexpected files and names. Each synthetic frame encodes its own index, so the
tests verify that every manifest row decodes to exactly the requested frame for both the
original and the manipulated video.

## Next phases

1. Pilot download (10 target ids, c0) after access approval -> run `prepare_dataset` and
   confirm directory names, pairing and frame counts on real data.
2. MTCNN face detection on the **original** frame, same box reused for its fakes
   (PyTorch CPU + facenet-pytorch, pending approval).
3. Analysis branches: Haar wavelet, multi-scale Laplacian/gradient, spectral-correlation
   NFA resampling, colour-space residuals -> chunked Parquet features.
4. Statistics (effect size, Wasserstein, histogram distances), cross-manipulation, optional
   compression study (c23/c40), figures and report.
