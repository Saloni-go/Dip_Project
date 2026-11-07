# Sourced by the sbatch scripts: activate the project env and move to the repo root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/Dip_Project}"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate dip-ffpp
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "[$(date '+%F %T')] job ${SLURM_JOB_ID:-local} on $(hostname), cpus=${SLURM_CPUS_PER_TASK:-?}, python=$(command -v python)"
