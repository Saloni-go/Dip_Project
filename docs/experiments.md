# Cross-manipulation, compression and decoding experiments

## Integration with the four branches

```
prepare_dataset (inventory, metadata, frame manifest)        -> outputs/<x>/{inventory,metadata,sampling}
preprocess_faces (crops, one crop window per target/frame)   -> outputs/<x>/faces
wavelet / spatial / resampling / colour branches             -> outputs/<x>/<branch>/features.parquet
statistical_analysis (integrate + video-level inference)     -> outputs/<x>/evaluation/runs/<run>/
experiments (this framework)                                 -> outputs/<x>/evaluation/runs/<run>/experiments/
```
The experiments never recompute features: they read the evaluation run (`effects.parquet`,
`compression_sensitivity.csv`) and the integrated long tables (`evaluation/features_long/*.parquet`),
so every comparison uses exactly the branch feature definitions.

## Cross-manipulation (works on the c0 pilot)

All four methods are generated from the same original target videos, so they can be compared on the
same video pairs. `commonality.csv` classifies each feature as `common_all`, `shared`, `specific`,
`mixed_sign` or `none` (based on the evaluation `supported` flag); `method_similarity.csv` correlates the
methods' effect-size profiles per family; `pairwise_methods.csv` tests method A vs B directly with the
per-video artefact difference E_t = D_t(A) - D_t(B) (exact/MC sign-flip, BH per family x pair).

## Compression (needs the c23 / c40 copies on disk)

**Data loading.** FF++ stores levels as `raw|c0`, `c23|hq`, `c40|lq` under each category; file names
(video ids `<target>` / `<target>_<source>`) and method labels are identical across levels.
`experiments.availability` scans the tree read-only and lists what is missing with the manual command
that would fetch it. **Nothing is downloaded automatically.**

**One configuration for all levels** (`configs/compression_study.yaml`, separate outputs dir):
* `dataset.compressions: [c0, c23, c40]` - one inventory/manifest across levels;
* `sampling.align_across_compressions: true` - identical frame indices per target at every level;
* `faces.box_reference: c0` - crop windows are detected on the c0 original and reused for c23/c40,
  so crops are spatially identical (the c23/c40 detections are still recorded for QA);
* resampling with fixed `preprocess: rank`, `jpeg_suppression: false` - an identical feature definition
  at every level (the paper's per-compression choice would change the definition with the level).

**Matching.** `xc_key = <category>/<video stem>/<frame index>` identifies the same crop across levels.
Unmatched items are excluded and recorded.

**Measures.** `feature_shift.csv`: what compression does to each feature (per category; video-level
shift, standardized shift, sign-flip p, Spearman, Lin's CCC between levels). `signal_retention.csv`:
real-vs-fake d_av at c0 vs c23/c40. `stability_classes.csv`: stable_retained, retained_unstable,
signal_lost, sign_flipped, emerges, no_signal, plus `compression_sensitive`. These are effect-size
comparisons within FF++; they do **not** show that any detector generalises across compression.

## Experimental controls (`controls.csv`, `limitations.csv`)

ids consistent across levels; identical frame indices; one face-preprocessing hash; shared crop
windows; equal resolution; one config hash per branch and fixed (not `auto`) compression-dependent
settings. Failures stop the experiment unless `--allow-failed-controls`; limitations are recorded per
item (target missing at a level, failed detection at one level, mismatched frames).

## Decoding investigation

**Motivation.** c23/c40 are H.264 encodes: I-frames are intra-coded, P/B-frames are motion-compensated
predictions with a coded residual, typically more coarsely quantised. Low-level statistics can depend on
frame type, and real and fake videos (separate encodes) need not share a GOP structure, so uniformly
sampled frames could mix frame types differently - a potential confound. Separately, frame i of one
compression copy must be checked to show the same picture as frame i of another (decoder behaviour,
timestamp rounding).

**What is measured** (sampled frames only; the default sampling is unchanged):
* `frame_decoding.parquet` - pict_type, keyframe flag, position in the GOP, GOP length, decoded
  timestamp vs `frame_index / fps` (`time_error`), frame counts ffprobe vs OpenCV;
* `frame_alignment.csv` - PSNR of frame i at c0 vs frames i+k (|k| <= 2) of the other copies; best
  offset should be 0;
* `frame_type_effects.csv` - is the compression change |x_level - x_c0| larger on I- or on P/B-frames
  (per-video paired, sign-flip test).

**I-frame manifest (optional, explicit).** `--write-iframe-manifest` writes
`sampling/frame_manifest_iframe.parquet`: per target, frames that are keyframes in every video of the
target group at all levels, evenly thinned to `iframe_n_frames`; targets with fewer than
`iframe_min_frames` shared keyframes are excluded and listed. It is used only when a run sets
`sampling.manifest_variant: iframe` (use a separate outputs dir). Caveat: keyframes shared by real and
fake encodes may be rare; the limitations file reports how many targets survive.

## Files

| File | Purpose |
|---|---|
| `src/ffpp_dip/experiments/availability.py` | read-only scan of compression copies, missing list with manual commands |
| `src/ffpp_dip/experiments/controls.py` | control checks and limitations ledger |
| `src/ffpp_dip/experiments/cross_method.py` | commonality classes, method similarity, pairwise method tests |
| `src/ffpp_dip/experiments/compression.py` | cross-level matching, feature shift, CCC, signal retention, stability classes |
| `src/ffpp_dip/experiments/decoding.py` | ffprobe frame tables, timestamp errors, frame alignment, frame-type effects, I-frame manifest |
| `src/ffpp_dip/experiments/pipeline.py`, `plots.py` | orchestration, figures from saved tables |
| `src/ffpp_dip/faces/preprocess.py` | opt-in `faces.box_reference` (default unchanged) and `sampling.manifest_variant` |
| `scripts/experiments.py`, `scripts/slurm/experiments.sbatch`, `scripts/slurm/compression_study.sbatch` | CLI and jobs |
| `configs/compression_study.yaml` | single configuration for c0 + c23 + c40 |
