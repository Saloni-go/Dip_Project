#!/bin/bash
#SBATCH --job-name=ffpp-comb-cv
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Feature-combination study on the main-study crop features (outputs/main50). Stages ONLY that study's
# outputs (STAGE_DATA=0: no videos), runs CV + permutation null + plots, syncs results back.
#   sbatch scripts/slurm/combination_cv.sbatch
#   STEP=plot sbatch scripts/slurm/combination_cv.sbatch
#   EXTRA_ARGS="--no-null" sbatch scripts/slurm/combination_cv.sbatch
#   STORE_OUT=$HOME/dip_ffpp_results sbatch scripts/slurm/combination_cv.sbatch   # if the /share1 quota is full
export CONFIG=configs/main50.yaml STAGE_DATA=0 NEED_GB="${NEED_GB:-15}" OUT_ONLY="${OUT_ONLY:-combination_cv}"  # CONFIG selects outputs/main50 for staging
source scripts/slurm/_env.sh
python -c "import sklearn, numpy, scipy; print('sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
python scripts/combination_cv.py "${STEP:-run}" --config configs/combination_cv.yaml --n-jobs "${SLURM_CPUS_PER_TASK:-4}" ${EXTRA_ARGS:-}
