# Sourced by the sbatch scripts: activate the env, cd to the repo, and (by default) stage storage.
#
# Storage on ADA: data/, outputs/, visualizations/ live on /share1/saloni.goyal/dip_ffpp, which is
# mounted ONLY on the login nodes. Unless STAGE=0, a job therefore
#   1. rsyncs /share1/.../data      -> /ssd_scratch/$USER/dip_ffpp/data   (shared per-node cache, incremental, flock)
#   2. rsyncs /share1/.../outputs/<study> (outputs.dir of $CONFIG) -> <job dir>/outputs/<study>
#   3. exports DIP_STORAGE=<job dir> so config.resolve_path maps data/, outputs/, visualizations/ there
#   4. on exit (success OR failure) rsyncs outputs/<study> and visualizations/ back with --update (no deletes,
#      never overwriting newer files)
#      and removes the job dir - finished shards of an interrupted job are kept, so re-submission resumes.
#      If any sync fails the job dir is KEPT (node-local) and its path is printed. Optional: STORE_OUT (other
#      destination, e.g. home when the /share1 file quota is full), OUT_ONLY (sync back one subdirectory only),
#      STORE_DATA (stage data/ from another store than outputs/).
# Transfers go over ssh to the login node ($STORE_HOST, key-based; set up 2026-11-07).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/Dip_Project}"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate dip-ffpp
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "[$(date '+%F %T')] job ${SLURM_JOB_ID:-local} on $(hostname), cpus=${SLURM_CPUS_PER_TASK:-?}, python=$(command -v python)"

STORE_HOST="${STORE_HOST:-ada-gw2.iiit.ac.in}"
STORE="${STORE:-/share1/saloni.goyal/dip_ffpp}"
STORE_DATA="${STORE_DATA:-$STORE}"   # where data/ is staged from (e.g. /share1 data with outputs kept in $HOME)
if [[ "${STAGE:-1}" != "0" && ! -d /share1 ]]; then
  NEED_GB="${NEED_GB:-45}"   # data cache (~29 GB for 50 ids) + outputs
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
    # skip the official downloader's partial files (tmpXXXXXXXX); exit 24 = files vanished during copy (harmless)
    # .*.part: partial files of scripts/prepare_dfd.py
    ( flock 9; eval $RS --exclude="'tmp????????'" --exclude="'.*.part'" "$STORE_HOST:$STORE_DATA/data/" "$SCR/data/" || [[ $? == 24 ]] ) 9>"$SCR/data.lock"
  fi
  # Only this study's outputs (outputs.dir of $CONFIG) are staged - never the whole outputs/ tree,
  # so a job cannot write stale copies of OTHER studies back (bug found 2026-11-07).
  # resolved with the project's loader so that inherited configs (base: ...) are handled
  OUTSUB=$(PYTHONPATH=src python -c "import sys; from ffpp_dip.config import load_config; d=load_config(sys.argv[1])['outputs']['dir']; print(d.split('outputs/',1)[1] if d.startswith('outputs/') else '')" "${CONFIG:-configs/default.yaml}")
  [[ -n "$OUTSUB" ]] || { echo "[stage] outputs.dir of ${CONFIG:-?} is not under outputs/ - refusing to stage"; exit 5; }
  mkdir -p "$JOBDIR/outputs/$OUTSUB"
  ssh -o BatchMode=yes "$STORE_HOST" "mkdir -p $STORE/outputs/$OUTSUB"
  eval $RS "$STORE_HOST:$STORE/outputs/$OUTSUB/" "$JOBDIR/outputs/$OUTSUB/"
  echo "[stage-in] $(du -sh "$SCR/data" | cut -f1) data (cache), $(du -sh "$JOBDIR/outputs" | cut -f1) outputs in $(( $(date +%s) - t0 ))s -> DIP_STORAGE=$JOBDIR"
  # STORE_OUT: where results go back to (default $STORE; e.g. a home directory when the /share1 file quota
  # is full). OUT_ONLY: sync back only these space-separated subdirectories of outputs/<study>/ instead of the
  # whole staged study.
  STORE_OUT="${STORE_OUT:-$STORE}"
  OUT_ONLY="${OUT_ONLY:-}"
  stage_out() {
    rc=$?
    local ok=1 sub subs
    read -r -a subs <<< "${OUT_ONLY:-.}"
    echo "[stage-out] exit $rc - syncing outputs/$OUTSUB/{${subs[*]}} and visualizations/ back to $STORE_HOST:$STORE_OUT"
    for sub in "${subs[@]}"; do
      [[ -d "$JOBDIR/outputs/$OUTSUB/$sub" ]] || { echo "[stage-out] nothing in outputs/$OUTSUB/$sub"; continue; }
      ssh -o BatchMode=yes "$STORE_HOST" "mkdir -p $STORE_OUT/outputs/$OUTSUB/$sub" || ok=0
      # --update: never replace a file that is newer on the store (written meanwhile by another job)
      eval $RS --update "$JOBDIR/outputs/$OUTSUB/$sub/" "$STORE_HOST:$STORE_OUT/outputs/$OUTSUB/$sub/" || { ok=0; echo "[stage-out] OUTPUT SYNC FAILED ($sub)"; }
    done
    ssh -o BatchMode=yes "$STORE_HOST" "mkdir -p $STORE_OUT/visualizations" || ok=0
    eval $RS --update "$JOBDIR/visualizations/" "$STORE_HOST:$STORE_OUT/visualizations/" || { ok=0; echo "[stage-out] VIS SYNC FAILED"; }
    # never delete the only copy of the results: keep the job dir whenever a sync failed
    if [[ "$ok" == "1" && "${KEEP_JOBDIR:-0}" != "1" ]]; then
      rm -rf "$JOBDIR"
    else
      echo "[stage-out] job dir KEPT on $(hostname): $JOBDIR (node-local; copy it off, then delete it)"
    fi
    exit $rc
  }
  trap stage_out EXIT
fi
