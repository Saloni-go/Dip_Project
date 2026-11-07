# Sourced by the sbatch scripts: activate the env, cd to the repo, and (by default) stage storage.
#
# Storage on ADA: data/, outputs/, visualizations/ live on /share1/saloni.goyal/dip_ffpp, which is
# mounted ONLY on the login nodes. Unless STAGE=0, a job therefore
#   1. rsyncs /share1/.../data      -> /ssd_scratch/$USER/dip_ffpp/data   (shared per-node cache, incremental, flock)
#   2. rsyncs /share1/.../outputs   -> /ssd_scratch/$USER/dip_ffpp/jobs/<jobid>/outputs
#   3. exports DIP_STORAGE=<job dir> so config.resolve_path maps data/, outputs/, visualizations/ there
#   4. on exit (success OR failure) rsyncs outputs/ and visualizations/ back to /share1 (no deletes)
#      and removes the job dir - finished shards of an interrupted job are kept, so re-submission resumes.
# Transfers go over ssh to the login node ($STORE_HOST, key-based; set up 2026-11-07).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/Dip_Project}"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate dip-ffpp
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "[$(date '+%F %T')] job ${SLURM_JOB_ID:-local} on $(hostname), cpus=${SLURM_CPUS_PER_TASK:-?}, python=$(command -v python)"

STORE_HOST="${STORE_HOST:-ada-gw2.iiit.ac.in}"
STORE="${STORE:-/share1/saloni.goyal/dip_ffpp}"
if [[ "${STAGE:-1}" != "0" && ! -d /share1 ]]; then
  NEED_GB="${NEED_GB:-20}"
  SCR=""
  for base in /ssd_scratch /scratch /tmp; do
    free=$(df -BG --output=avail "$base" 2>/dev/null | tail -1 | tr -dc 0-9)
    if [[ -n "$free" && "$free" -ge "$NEED_GB" ]] && mkdir -p "$base/$USER/dip_ffpp" 2>/dev/null; then
      SCR="$base/$USER/dip_ffpp"; break
    fi
    echo "[stage] $base unusable (free ${free:-?} GB, need $NEED_GB GB)"
  done
  [[ -n "$SCR" ]] || { echo "[stage] no scratch area with $NEED_GB GB free on $(hostname)"; exit 4; }
  echo "[stage] using $SCR"
  JOBDIR="$SCR/jobs/${SLURM_JOB_ID:-$$}"
  mkdir -p "$SCR/data" "$JOBDIR/outputs" "$JOBDIR/visualizations"
  ln -sfn "$SCR/data" "$JOBDIR/data"
  export DIP_STORAGE="$JOBDIR"
  RS="rsync -a --partial -e 'ssh -o BatchMode=yes'"
  t0=$(date +%s)
  if [[ "${STAGE_DATA:-1}" != "0" ]]; then
    ( flock 9; eval $RS "$STORE_HOST:$STORE/data/" "$SCR/data/" ) 9>"$SCR/data.lock"
  fi
  eval $RS "$STORE_HOST:$STORE/outputs/" "$JOBDIR/outputs/"
  echo "[stage-in] $(du -sh "$SCR/data" | cut -f1) data (cache), $(du -sh "$JOBDIR/outputs" | cut -f1) outputs in $(( $(date +%s) - t0 ))s -> DIP_STORAGE=$JOBDIR"
  stage_out() {
    rc=$?
    echo "[stage-out] exit $rc - syncing outputs/ and visualizations/ back to $STORE_HOST:$STORE"
    eval $RS "$JOBDIR/outputs/" "$STORE_HOST:$STORE/outputs/" || echo "[stage-out] OUTPUT SYNC FAILED - results remain in $JOBDIR"
    eval $RS "$JOBDIR/visualizations/" "$STORE_HOST:$STORE/visualizations/" || echo "[stage-out] VIS SYNC FAILED"
    [[ "${KEEP_JOBDIR:-0}" == "1" ]] || rm -rf "$JOBDIR"
    exit $rc
  }
  trap stage_out EXIT
fi
