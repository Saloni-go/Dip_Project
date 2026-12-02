#!/bin/bash
#SBATCH --job-name=ffpp-comp-cv
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# Compression analysis with the repeated-CV combination framework (report II.18) on the compression-study crop
# features. Same plain venv as combination_cv.sbatch (no conda, no _env.sh staging).
#
# One-time setup on the login node:
#   python3 -m venv ~/venvs/combcv && ~/venvs/combcv/bin/pip install -r requirements-combination_cv.txt
#
# Inputs: $FEATURES/{wavelet,spatial,colour,resampling[_grid16]}/features.parquet (c0+c23+c40), optional
#         II.6 statistics under $FEATURES/evaluation[_grid16]/runs/compression/. Default FEATURES = <repo>/outputs/compression50.
# Outputs: outputs/compression50/compression_cv/runs/<run>/ and visualizations/compression50/compression_cv/<run>/.
#   sbatch scripts/slurm/compression_cv.sbatch                                              # items 1-3
#   CONFIG=configs/compression_cv_grid16.yaml sbatch scripts/slurm/compression_cv.sbatch    # item 4 (grid-fixed resampling)
#   EXTRA_ARGS="--no-null" sbatch scripts/slurm/compression_cv.sbatch                       # without the permutation null
#   STEP=plot sbatch scripts/slurm/compression_cv.sbatch                                    # figures from saved results
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/Dip_Project}"
VENV="${VENV:-$HOME/venvs/combcv}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; else echo "no venv at $VENV (see setup above)"; exit 1; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
CONFIG="${CONFIG:-configs/compression_cv.yaml}"
ROOT="${DIP_STORAGE:-$PWD}"
FEATURES="${FEATURES:-$ROOT/outputs/compression50}"
echo "[$(date '+%F %T')] job ${SLURM_JOB_ID:-local} on $(hostname), cpus=${SLURM_CPUS_PER_TASK:-?}, config=$CONFIG, features=$FEATURES"
PY="$VENV/bin/python"                          # explicit path: never a module / system python on the compute node
echo "python: $PY -> $(readlink -f "$PY") ($("$PY" -V 2>&1))"
"$PY" -c "import sys, sklearn, numpy, scipy; print(sys.prefix, 'sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)" || {
  echo "the venv's python cannot import the packages on $(hostname): its base interpreter differs from the login node's."
  echo "recreate the venv with a python available on the compute nodes (see the setup line above)"; exit 1; }
"$PY" scripts/compression_cv.py "${STEP:-run}" --config "$CONFIG" --inputs-dir "$FEATURES" \
  --n-jobs "${SLURM_CPUS_PER_TASK:-4}" ${EXTRA_ARGS:-}
echo "[$(date '+%F %T')] done"
