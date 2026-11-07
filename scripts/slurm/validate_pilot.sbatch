#!/bin/bash
#SBATCH --job-name=ffpp-validate
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Inventory + metadata (full decode) + manifest, then validation against the server manifest.
#   CONFIG=configs/pilot.yaml MANIFEST=outputs/pilot/server_manifest_raw.tsv sbatch scripts/slurm/validate_pilot.sbatch
source scripts/slurm/_env.sh
CONFIG="${CONFIG:-configs/pilot.yaml}"
MANIFEST="${MANIFEST:-outputs/pilot/server_manifest_raw.tsv}"
python scripts/prepare_dataset.py all --config "$CONFIG"
python scripts/validate_download.py --config "$CONFIG" --server-manifest "$MANIFEST" \
       --title "FaceForensics++ pilot (10 ids, raw/c0) validation"
