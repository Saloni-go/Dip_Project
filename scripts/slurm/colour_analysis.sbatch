#!/bin/bash
#SBATCH --job-name=ffpp-colour
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Colour branch: extract (restartable per face shard) -> compare -> plot.
#   CONFIG=configs/pilot.yaml sbatch scripts/slurm/colour_analysis.sbatch
source scripts/slurm/_env.sh
python scripts/colour_analysis.py "${STEP:-all}" --config "${CONFIG:-configs/pilot.yaml}" ${EXTRA_ARGS:-}
