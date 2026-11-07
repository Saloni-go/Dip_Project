#!/bin/bash
#SBATCH --job-name=ffpp-tests
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Submit from the repo root:  sbatch scripts/slurm/run_tests.sbatch
export STAGE=0   # tests use node-local /tmp only
source scripts/slurm/_env.sh
export TMPDIR="$(mktemp -d /tmp/ffpp_tests_${SLURM_JOB_ID:-x}_XXXX)"
trap 'rm -rf "$TMPDIR"' EXIT
python -m pytest -v tests
echo "leftover synthetic dirs: $(ls -d "$TMPDIR"/ffpp_* 2>/dev/null | wc -l)"
