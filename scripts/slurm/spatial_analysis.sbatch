#!/bin/bash
#SBATCH --job-name=ffpp-spatial
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Laplacian pyramid / gradient branch: extract (restartable per face shard) -> compare -> plot.
#   CONFIG=configs/pilot.yaml sbatch scripts/slurm/spatial_analysis.sbatch
#   STEP=plot CONFIG=configs/pilot.yaml sbatch scripts/slurm/spatial_analysis.sbatch
source scripts/slurm/_env.sh
python scripts/spatial_analysis.py "${STEP:-all}" --config "${CONFIG:-configs/pilot.yaml}" ${EXTRA_ARGS:-}
