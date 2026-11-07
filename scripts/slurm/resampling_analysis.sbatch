#!/bin/bash
#SBATCH --job-name=ffpp-resampling
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Spectral-correlation resampling detection (Li et al., 2025) on native crops + 224 positive control.
#   CONFIG=configs/pilot.yaml sbatch scripts/slurm/resampling_analysis.sbatch
#   STEP=compare CONFIG=configs/pilot.yaml sbatch scripts/slurm/resampling_analysis.sbatch
#   EXTRA_ARGS="--variant official_code --out outputs/pilot_codevariant" sbatch scripts/slurm/resampling_analysis.sbatch
source scripts/slurm/_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # parallelism comes from worker processes
python scripts/resampling_analysis.py "${STEP:-all}" --config "${CONFIG:-configs/pilot.yaml}" ${EXTRA_ARGS:-}
