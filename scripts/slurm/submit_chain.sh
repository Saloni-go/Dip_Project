#!/bin/bash
# Submit the full analysis as a SLURM dependency chain (run on the login node, from the repo root).
#   bash scripts/slurm/submit_chain.sh configs/pilot.yaml pilot
#   bash scripts/slurm/submit_chain.sh configs/compression_study.yaml compression
#   EXCLUDE_NODES=gnode012 bash ...   (skip nodes whose local scratch is full)
# Chain: validate (inventory + metadata + manifest + download check)
#        -> faces -> {wavelet, spatial, resampling, colour} in parallel
#        -> statistics -> experiments (+ decoding for the compression study)
set -euo pipefail
CONFIG="${1:?config}"; TAG="${2:?tag}"
sub() { sbatch --parsable ${EXCLUDE_NODES:+--exclude=$EXCLUDE_NODES} --job-name="$1" ${3:+--dependency=afterok:$3} --export=ALL,CONFIG="$CONFIG",STEP=all${4:+,$4} "$2"; }
case "$TAG" in
  compression) MAN="outputs/compression/server_manifest_all.tsv" ;;
  *)           MAN="outputs/pilot/server_manifest_raw.tsv" ;;
esac
MAN="${MANIFEST:-$MAN}"
v=$(sub "${TAG}-validate" scripts/slurm/validate_pilot.sbatch "" "MANIFEST=$MAN")
f=$(sub "${TAG}-faces" scripts/slurm/preprocess_faces.sbatch "$v")
w=$(sub "${TAG}-wavelet" scripts/slurm/wavelet_analysis.sbatch "$f")
s=$(sub "${TAG}-spatial" scripts/slurm/spatial_analysis.sbatch "$f")
r=$(sub "${TAG}-resampling" scripts/slurm/resampling_analysis.sbatch "$f")
c=$(sub "${TAG}-colour" scripts/slurm/colour_analysis.sbatch "$f")
st=$(sub "${TAG}-stats" scripts/slurm/statistical_analysis.sbatch "$w:$s:$r:$c")
x=$(sub "${TAG}-experiments" scripts/slurm/experiments.sbatch "$st" "EXTRA_ARGS=--allow-failed-controls")
echo "validate=$v faces=$f wavelet=$w spatial=$s resampling=$r colour=$c stats=$st experiments=$x"
