#!/bin/bash
#SBATCH --job-name=ffpp-comb-cv
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Feature-combination study (report II.17) on the main-study crop features. Self-contained: no conda and no
# scripts/slurm/_env.sh staging - it uses a plain Python venv and reads the features where they are.
#
# One-time setup on the login node (system python3, no conda needed):
#   python3 -m venv ~/venvs/combcv && ~/venvs/combcv/bin/pip install -r requirements-combination_cv.txt
#
# Inputs: $FEATURES/{wavelet,spatial,colour,resampling}/features.parquet (+ optional
#         $FEATURES/evaluation/runs/main/effects.csv). Default FEATURES = <repo>/outputs/main50.
# Outputs: <repo>/outputs/main50/combination_cv/runs/<run>/ and <repo>/visualizations/main50/combination_cv/<run>/
#   (or under $DIP_STORAGE if set). Submit from the repo root:
#   sbatch scripts/slurm/combination_cv.sbatch
#   FEATURES=/path/to/main50 sbatch scripts/slurm/combination_cv.sbatch   # features stored elsewhere
#   EXTRA_ARGS="--no-null" sbatch scripts/slurm/combination_cv.sbatch      # quick run without the permutation null
#   STEP=plot sbatch scripts/slurm/combination_cv.sbatch                   # figures from saved results
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/Dip_Project}"
VENV="${VENV:-$HOME/venvs/combcv}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; else echo "no venv at $VENV (see setup above)"; exit 1; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1   # parallelism comes from joblib workers
ROOT="${DIP_STORAGE:-$PWD}"
FEATURES="${FEATURES:-$ROOT/outputs/main50}"
for f in wavelet spatial colour resampling; do
  [[ -f "$FEATURES/$f/features.parquet" ]] || { echo "missing $FEATURES/$f/features.parquet"; exit 1; }
done
[[ -f "$FEATURES/evaluation/runs/main/effects.csv" ]] || echo "note: no effects.csv - the agreement-with-statistics table is skipped"
echo "[$(date '+%F %T')] job ${SLURM_JOB_ID:-local} on $(hostname), cpus=${SLURM_CPUS_PER_TASK:-?}, features=$FEATURES"
python -c "import sklearn, numpy, scipy; print('sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
python scripts/combination_cv.py "${STEP:-run}" --config configs/combination_cv.yaml --inputs-dir "$FEATURES" \
  --n-jobs "${SLURM_CPUS_PER_TASK:-4}" ${EXTRA_ARGS:-}
echo "[$(date '+%F %T')] done"
