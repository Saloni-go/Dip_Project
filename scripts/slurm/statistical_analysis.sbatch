#!/bin/bash
#SBATCH --job-name=ffpp-stats
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Integrated statistics after the four branches: integrate -> analyze -> plot.
#   CONFIG=configs/pilot.yaml sbatch scripts/slurm/statistical_analysis.sbatch
#   STEP=plot CONFIG=configs/pilot.yaml sbatch scripts/slurm/statistical_analysis.sbatch   # figures only
source scripts/slurm/_env.sh
python scripts/statistical_analysis.py "${STEP:-all}" --config "${CONFIG:-configs/pilot.yaml}" ${EXTRA_ARGS:-}
