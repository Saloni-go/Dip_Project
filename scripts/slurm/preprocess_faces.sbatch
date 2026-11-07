#!/bin/bash
#SBATCH --job-name=ffpp-faces
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Face detection + 1.3x square crops + 224x224 shards, then QA sheets. CPU-only MTCNN.
#   CONFIG=configs/pilot.yaml sbatch scripts/slurm/preprocess_faces.sbatch
# Re-submitting resumes: finished shards (same config hash) are skipped.
source scripts/slurm/_env.sh
python scripts/preprocess_faces.py all --config "${CONFIG:-configs/pilot.yaml}" ${EXTRA_ARGS:-}
