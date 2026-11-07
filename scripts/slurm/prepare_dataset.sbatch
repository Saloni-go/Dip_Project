#!/bin/bash
#SBATCH --job-name=ffpp-prep
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Submit from the repo root, e.g.
#   sbatch scripts/slurm/prepare_dataset.sbatch                       # all steps, configs/default.yaml
#   STEP=metadata CONFIG=configs/pilot.yaml sbatch scripts/slurm/prepare_dataset.sbatch
# Re-submitting after a crash resumes: metadata probes are cached in outputs/.../probe_cache.jsonl
source scripts/slurm/_env.sh
python scripts/prepare_dataset.py "${STEP:-all}" --config "${CONFIG:-configs/default.yaml}"
