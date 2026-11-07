#!/bin/bash
#SBATCH --job-name=ffpp-download
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# DEPRECATED on ADA: compute nodes cannot see /share1. Use scripts/download_ffpp_login.sh on the login node.
# Official FF++ download (script from the FF++ authors, kept outside the repo).
#   N=10 COMP=raw sbatch scripts/slurm/download_ffpp.sbatch
# Re-submitting resumes: the official script skips files that already exist.
source scripts/slurm/_env.sh
N="${N:?set N (number of videos per category)}"; COMP="${COMP:-raw}"
DL="${DL:-$HOME/ffpp_tools/download-FaceForensics.py}"
OUT="${OUT:-/share1/saloni.goyal/dip_ffpp/data/FaceForensics}"
DATASETS="${DATASETS:-original Deepfakes Face2Face FaceSwap NeuralTextures}"
# /share1 quota is 3000 files; ~450 belong to other projects (checked with `quota -s` on the login
# node, which compute nodes lack). Budget for this project directory:
MAX_FILES="${MAX_FILES:-2300}"

count_share1() { find /share1/saloni.goyal/dip_ffpp 2>/dev/null | wc -l || true; }
used=$(count_share1)
echo "dip_ffpp entries before: $used (budget $MAX_FILES)"
if (( used + 5 * N + 30 > MAX_FILES )); then
  echo "ABORT: download would exceed file budget"; exit 2
fi
sha256sum "$DL"

clean_partials() {  # leftovers of an interrupted official download: tempfile.mkstemp() -> tmpXXXXXXXX
  find "$OUT" -path '*/videos/*' -type f -regextype posix-extended -regex '.*/tmp[a-z0-9_]{8}$' -print -delete || true
}

ok=0
for attempt in 1 2 3; do
  echo "=== attempt $attempt $(date '+%F %T')"
  clean_partials
  ok=1
  for D in $DATASETS; do
    echo "--- $D ($COMP, first $N)"
    # newline answers the script's terms-of-use prompt (access granted to saloni.goyal by the FF++ authors)
    printf '\n' | python "$DL" "$OUT" -d "$D" -c "$COMP" -t videos -n "$N" --server EU2 || ok=0
  done
  (( ok )) && break
  sleep 60
done
clean_partials
echo "=== finished $(date '+%F %T') status=$( (( ok )) && echo OK || echo FAILED )"
echo "mp4 files under $OUT: $(find "$OUT" -name '*.mp4' | wc -l)"
du -sh "$OUT"
echo "dip_ffpp entries after: $(count_share1)"
(( ok ))
