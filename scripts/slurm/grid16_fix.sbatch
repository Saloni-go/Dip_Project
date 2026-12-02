#!/bin/bash
#SBATCH --job-name=grid16-fix
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out
# Resampling re-run with H.264 macroblock-grid suppression (k N/16) and everything downstream of it:
# resampling extract/compare/plot -> statistics (all families, resampling replaced) -> combination (if configured).
# Writes only the *_grid16 directories; the original results are never touched.
#   STORE_OUT=$HOME/dip_ffpp_results CONFIG=configs/main50_grid16.yaml sbatch scripts/slurm/grid16_fix.sbatch
#   STORE_OUT=$HOME/dip_ffpp_results CONFIG=configs/compression50_grid16.yaml sbatch scripts/slurm/grid16_fix.sbatch
export OUT_ONLY="${OUT_ONLY:-resampling_grid16 evaluation_grid16 combination_grid16}"
source scripts/slurm/_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CFG="${CONFIG:-configs/main50_grid16.yaml}"
python scripts/resampling_analysis.py all --config "$CFG"
python scripts/statistical_analysis.py all --config "$CFG"
if python -c "import sys,yaml; d=yaml.safe_load(open(sys.argv[1])); sys.exit(0 if 'combination' in d else 1)" "$CFG"; then
  python scripts/combination_analysis.py all --config "$CFG"
fi
