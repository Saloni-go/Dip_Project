#!/bin/bash
# Official FF++ download, run on the LOGIN node (compute nodes cannot see /share1). Network I/O only.
#   N=10 COMPS="raw c23 c40" nohup bash scripts/download_ffpp_login.sh > logs/download_login.log 2>&1 &
# Re-running resumes: the official script skips files that already exist; partial tmp files are removed.
set -uo pipefail
N="${N:?set N}"; COMPS="${COMPS:-raw}"
DL="${DL:-$HOME/ffpp_tools/download-FaceForensics.py}"
OUT="${OUT:-/share1/saloni.goyal/dip_ffpp/data/FaceForensics}"
DATASETS="${DATASETS:-original Deepfakes Face2Face FaceSwap NeuralTextures}"
PY="${PY:-$HOME/miniforge3/envs/dip-ffpp/bin/python}"
MAX_FILES="${MAX_FILES:-2300}"
used=$(find /share1/saloni.goyal/dip_ffpp | wc -l)
need=$(( 5 * N * $(echo $COMPS | wc -w) + 40 ))
echo "[$(date '+%F %T')] dip_ffpp entries $used, this download adds <= $need (budget $MAX_FILES)"
(( used + need > MAX_FILES )) && { echo "ABORT: file budget"; exit 2; }
sha256sum "$DL"
clean() { find "$OUT" -path '*/videos/*' -type f -regextype posix-extended -regex '.*/tmp[a-z0-9_]{8}$' -print -delete 2>/dev/null || true; }
status=0
for C in $COMPS; do
  for D in $DATASETS; do
    for attempt in 1 2 3; do
      clean
      echo "[$(date '+%F %T')] --- $D $C (first $N), attempt $attempt"
      # newline answers the terms-of-use prompt (access granted to saloni.goyal by the FF++ authors)
      if printf '\n' | nice -n 10 "$PY" "$DL" "$OUT" -d "$D" -c "$C" -t videos -n "$N" --server EU2; then break; fi
      [[ $attempt == 3 ]] && { echo "FAILED $D $C"; status=1; }
      sleep 30
    done
  done
done
clean
echo "[$(date '+%F %T')] finished status=$status; mp4 files: $(find "$OUT" -name '*.mp4' | wc -l); $(du -sh "$OUT" | cut -f1)"
exit $status
