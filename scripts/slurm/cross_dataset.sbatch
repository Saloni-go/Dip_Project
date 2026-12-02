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
export CONFIG="${CONFIG:-configs/dfd50.yaml}" STORE="${STORE:-$HOME/dip_dfd}" STAGE_DATA=0 NEED_GB="${NEED_GB:-15}" \
       OUT_ONLY="${OUT_ONLY:-cross_dataset}"
source scripts/slurm/_env.sh
export OMP_NUM_THREADS=1
FF=outputs/compression50
FFP="${FFPP_STORE:-/share1/saloni.goyal/dip_ffpp}"; FFR="${FFPP_RESULTS:-$HOME/dip_ffpp_results}"
for d in wavelet spatial colour; do
  mkdir -p "$DIP_STORAGE/$FF/$d"
  rsync -a -e 'ssh -o BatchMode=yes' "$STORE_HOST:$FFP/$FF/$d/features.parquet" "$DIP_STORAGE/$FF/$d/"
done
mkdir -p "$DIP_STORAGE/$FF"
rsync -am -e 'ssh -o BatchMode=yes' --include='*/' --include='resampling_grid16/features.parquet' \
      --include='evaluation_grid16/runs/*/effects.parquet' --include='combination_grid16/metrics.csv' --exclude='*' \
      "$STORE_HOST:$FFR/$FF/" "$DIP_STORAGE/$FF/"
python scripts/cross_dataset.py --ffpp-config configs/compression50_grid16.yaml --dfd-config "$CONFIG" \
       --out outputs/dfd50/cross_dataset ${EXTRA_ARGS:-}
