#!/bin/bash
#SBATCH --job-name=resampling-refcheck
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Cross-check of our resampling detector against the authors code (see the script docstring).
export STAGE=0
source scripts/slurm/_env.sh
IRD="${IRD:-$HOME/ffpp_tools/ird}"; OUT=reports/reference_check
"$HOME/miniforge3/envs/ird-ref/bin/python" scripts/validate_resampling_vs_reference.py --mode reference --ird "$IRD" --out "$OUT"
python scripts/validate_resampling_vs_reference.py --mode ours --ird "$IRD" --out "$OUT"
