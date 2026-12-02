#!/bin/bash
#SBATCH --job-name=temporal
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Temporal analysis: clip extraction -> video-level statistics -> combination (families tstatic + temporal).
#   STORE_OUT=$HOME/dip_ffpp_results CONFIG=configs/temporal_pilot.yaml sbatch scripts/slurm/temporal.sbatch
CFG="${CONFIG:-configs/temporal_pilot.yaml}"
source scripts/slurm/_env.sh
# results to copy back (read by the stage-out trap at exit): the three output directories of this config
SUB=$(PYTHONPATH=src python -c "import sys; from ffpp_dip.config import load_config; c=load_config(sys.argv[1]); print(c['branch_dirs'].get('temporal','temporal'), c['evaluation']['dir_name'], c['combination']['dir_name'])" "$CFG")
export OUT_ONLY="${OUT_ONLY:-$SUB}"
echo "[temporal] results: $OUT_ONLY"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/temporal_analysis.py extract --config "$CFG"
python scripts/statistical_analysis.py all --config "$CFG"
python scripts/combination_analysis.py all --config "$CFG"
