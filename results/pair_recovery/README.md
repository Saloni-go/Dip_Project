# Excluded-pair recovery

The audit compares the available-video inventory with the identical retained target/method sets in
the c23 and c40 frame-alignment export. The 36 omitted pairs cover the same 18 targets for Face2Face
and NeuralTextures. The source files were read from the existing FF++ distribution. The local
c23 and c40 files were byte-size checked against the inventory.

| Input | Face2Face mapped | NeuralTextures mapped | Total mapped |
|---|---:|---:|---:|
| c23, full videos | 16 / 18 | 18 / 18 | 34 / 36 |
| c40, full videos | 14 / 18 | 16 / 18 | 30 / 36 |
| c0, 48-frame prefixes of targets 253 and 469 | 2 / 2 | 2 / 2 | 4 / 4 |

Run `scripts/audit_pair_recovery.py --root <FF++ root> --compression <level> --out <csv>`.
The c0 pilot used the first 48 packets of each listed original and manipulation, remuxed without
re-encoding from the provider MP4. Its frame counts and candidate ranges apply to those prefixes.

To apply a recovered mapping, read original frame `i + fake_to_original_frame_offset` for fake
frame `i` in the half-open interval `[fake_frame_start, fake_frame_stop)`. Slice the original
horizontally from `original_crop_left` for `fake_width` pixels. The fake retains its native width.
For an ambiguous row, the listed coordinates describe the proposed fit. The column
`accepted_offsets_in_separate_ranges` lists each candidate that passes in a different segment.
Only `status=recovered` identifies a unique verified fit. These mappings are separate from the
164-pair main analysis. Re-extraction is needed to measure how exclusions affected its estimates.
