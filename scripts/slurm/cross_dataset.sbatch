#!/bin/bash
#SBATCH --job-name=cross-dataset
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Cross-dataset validation FF++ <-> DFD (scripts/cross_dataset.py; report Section II.19). No video data needed.
# Stages the DFD study from $HOME/dip_dfd and the FF++ compression-study features it needs (wavelet, spatial,
# colour from /share1; H.264-fixed resampling, its evaluation and combination from $HOME/dip_ffpp_results).
#   CONFIG=configs/dfd50.yaml STORE=$HOME/dip_dfd sbatch scripts/slurm/cross_dataset.sbatch
#   FFPP_SET=temporal CONFIG=configs/dfd_temporal_raw.yaml sbatch scripts/slurm/cross_dataset.sbatch
# FFPP_SET=temporal: temporal analysis, FF++ configs/temporal50.yaml (c0) vs CONFIG=configs/dfd_temporal_raw.yaml;
# FFPP_SET=temporal_comp: FF++ configs/temporal_compression50.yaml vs CONFIG=configs/dfd_temporal.yaml (c23 / c40).
if [[ "${FFPP_SET:-frame}" == "temporal" ]]; then
  export CONFIG="${CONFIG:-configs/dfd_temporal_raw.yaml}" OUT_ONLY="${OUT_ONLY:-cross_dataset_temporal}"
  FFCFG=configs/temporal50.yaml; OUTDIR=outputs/dfd_raw/cross_dataset_temporal
elif [[ "${FFPP_SET:-frame}" == "temporal_comp" ]]; then
  export CONFIG="${CONFIG:-configs/dfd_temporal.yaml}" OUT_ONLY="${OUT_ONLY:-cross_dataset_temporal}"
  FFCFG=configs/temporal_compression50.yaml; OUTDIR=outputs/dfd50/cross_dataset_temporal
else
  export CONFIG="${CONFIG:-configs/dfd50.yaml}" OUT_ONLY="${OUT_ONLY:-cross_dataset}"
  FFCFG=configs/compression50_grid16.yaml; OUTDIR=outputs/dfd50/cross_dataset
fi
export STORE="${STORE:-$HOME/dip_dfd}" STAGE_DATA=0 NEED_GB="${NEED_GB:-15}"
source scripts/slurm/_env.sh
export OMP_NUM_THREADS=1
FFP="${FFPP_STORE:-/share1/saloni.goyal/dip_ffpp}"; FFR="${FFPP_RESULTS:-$HOME/dip_ffpp_results}"
if [[ "${FFPP_SET:-frame}" == "temporal" ]]; then
  FF=outputs/main50; mkdir -p "$DIP_STORAGE/$FF"
  rsync -am -e 'ssh -o BatchMode=yes' --include='*/' --include='temporal50/features.parquet' \
        --include='evaluation_temporal50/runs/*/effects.parquet' --include='combination_temporal50/metrics.csv' \
        --exclude='*' "$STORE_HOST:$FFR/$FF/" "$DIP_STORAGE/$FF/"
elif [[ "${FFPP_SET:-frame}" == "temporal_comp" ]]; then
  FF=outputs/compression50; mkdir -p "$DIP_STORAGE/$FF"
  rsync -am -e 'ssh -o BatchMode=yes' --include='*/' --include='temporal_comp50/features.parquet' \
        --include='evaluation_temporal_comp50/runs/*/effects.parquet' --include='combination_temporal_comp50/metrics.csv' \
        --exclude='*' "$STORE_HOST:$FFR/$FF/" "$DIP_STORAGE/$FF/"
else
  FF=outputs/compression50
  for d in wavelet spatial colour; do
    mkdir -p "$DIP_STORAGE/$FF/$d"
    rsync -a -e 'ssh -o BatchMode=yes' "$STORE_HOST:$FFP/$FF/$d/features.parquet" "$DIP_STORAGE/$FF/$d/"
  done
  mkdir -p "$DIP_STORAGE/$FF"
  rsync -am -e 'ssh -o BatchMode=yes' --include='*/' --include='resampling_grid16/features.parquet' \
        --include='evaluation_grid16/runs/*/effects.parquet' --include='combination_grid16/metrics.csv' --exclude='*' \
        "$STORE_HOST:$FFR/$FF/" "$DIP_STORAGE/$FF/"
fi
python scripts/cross_dataset.py --ffpp-config "$FFCFG" --dfd-config "$CONFIG" --out "$OUTDIR" ${EXTRA_ARGS:-}
