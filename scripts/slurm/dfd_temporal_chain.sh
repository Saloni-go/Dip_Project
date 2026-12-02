#!/bin/bash
# Temporal analysis on raw DFD (configs/dfd_temporal_raw.yaml) and its comparison with FF++ (temporal50), as a
# SLURM chain. Run on the login node from the repo root, after the raw download (scripts/prepare_dfd.py --comps raw).
# Data on /share1 (STORE_DATA), outputs in $HOME/dip_dfd (STORE).
# Chain: validate (metadata + frame map + manifest; the job exits 1 when any pair is unusable although everything
#        is written, so the temporal job runs afterany and fails by itself if the manifest is missing)
#        -> temporal (clips, statistics, combination) -> cross_dataset with FFPP_SET=temporal
set -euo pipefail
export CONFIG=configs/dfd_temporal_raw.yaml STORE="${STORE:-$HOME/dip_dfd}" \
       STORE_DATA="${STORE_DATA:-/share1/saloni.goyal/dip_ffpp}" NEED_GB="${NEED_GB:-90}"
sub() { sbatch --parsable ${EXCLUDE_NODES:+--exclude=$EXCLUDE_NODES} --job-name="$1" ${3:+--dependency=$3} \
          --export=ALL${4:+,$4} "$2"; }
v=$(sub dfdraw-validate scripts/slurm/validate_pilot.sbatch "" "MANIFEST=data/DFD_raw/server_manifest.tsv")
t=$(sub dfdraw-temporal scripts/slurm/temporal.sbatch "afterany:$v")
x=$(sub dfdraw-cross scripts/slurm/cross_dataset.sbatch "afterok:$t" \
      "CONFIG=configs/dfd_temporal_raw.yaml,FFPP_SET=temporal")
echo "validate=$v temporal=$t cross=$x"
