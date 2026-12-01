#!/bin/bash
#SBATCH --job-name=combination
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Combination of the four feature families within and across compression levels (no video data needed).
#   CONFIG=configs/compression50.yaml sbatch scripts/slurm/combination.sbatch
#   STORE_OUT=$HOME/dip_ffpp_results CONFIG=configs/compression50.yaml sbatch ...   # /share1 file quota full
#   STEP=plot CONFIG=configs/compression50.yaml sbatch scripts/slurm/combination.sbatch
export STAGE_DATA=0 NEED_GB="${NEED_GB:-15}" OUT_ONLY="${OUT_ONLY:-combination}"  # only results go back
source scripts/slurm/_env.sh
export OMP_NUM_THREADS=1   # parallelism comes from joblib workers, one thread each
python scripts/combination_analysis.py "${STEP:-all}" --config "${CONFIG:-configs/compression50.yaml}" ${EXTRA_ARGS:-}
