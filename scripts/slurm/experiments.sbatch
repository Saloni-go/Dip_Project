#!/bin/bash
#SBATCH --job-name=ffpp-experiments
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Cross-manipulation / compression / decoding experiments (never downloads data).
#   CONFIG=configs/compression_study.yaml sbatch scripts/slurm/experiments.sbatch
#   STEP=cross_method CONFIG=configs/pilot.yaml sbatch scripts/slurm/experiments.sbatch
source scripts/slurm/_env.sh
python scripts/experiments.py "${STEP:-all}" --config "${CONFIG:-configs/compression_study.yaml}" ${EXTRA_ARGS:-}
