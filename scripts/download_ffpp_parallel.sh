#!/usr/bin/env bash
# Download the FF++ pilot subset with bounded concurrency and HTTP range resume.
# Usage: JOBS=6 N=10 OUT=data/FaceForensics bash scripts/download_ffpp_parallel.sh
# The caller must already have accepted the official FaceForensics++ terms of use.
set -euo pipefail

N="${N:-10}"
JOBS="${JOBS:-6}"
OUT="${OUT:-data/FaceForensics}"
COMP="${COMP:-raw}"
BASE="https://kaldir.vc.in.tum.de/faceforensics/v3"
METHODS_TEXT="${METHODS:-Deepfakes Face2Face FaceSwap NeuralTextures}"
read -r -a METHODS <<< "$METHODS_TEXT"

if ! [[ "$N" =~ ^[1-9][0-9]*$ && "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo 'N and JOBS must be positive integers.' >&2
  exit 2
fi

mkdir -p "$OUT"
if [[ $(df -Pk "$OUT" | awk 'NR==2 {print $4}') -lt 8388608 ]]; then
  echo 'At least 8 GB of free space is required for this pilot.' >&2
  exit 2
fi

manifest=$(mktemp)
tasks=$(mktemp)
trap 'rm -f "$manifest" "$tasks"' EXIT
curl --fail --location --retry 5 --retry-all-errors -o "$manifest" "$BASE/misc/filelist.json"

python3 - "$manifest" "$tasks" "$OUT" "$BASE" "$N" "$COMP" "${METHODS[@]}" <<'PY'
import json
import sys
from pathlib import Path

manifest, tasks, _output, base, count, compression, *methods = sys.argv[1:]
pairs = json.loads(Path(manifest).read_text())
count = int(count)
original_ids = [video_id for pair in pairs for video_id in pair][:count]
rows = []
for video_id in original_ids:
    relative = f"original_sequences/youtube/{compression}/videos/{video_id}.mp4"
    rows.append((relative, f"{base}/{relative}"))
for method in methods:
    # Match the official downloader's order: forward and reverse per pair.
    names = [name for pair in pairs for name in (f"{pair[0]}_{pair[1]}", f"{pair[1]}_{pair[0]}")][:count]
    for name in names:
        relative = f"manipulated_sequences/{method}/{compression}/videos/{name}.mp4"
        rows.append((relative, f"{base}/{relative}"))
with Path(tasks).open("w") as f:
    for relative, url in rows:
        f.write(f"{relative}\t{url}\n")
print(f"Queued {len(rows)} videos: {len(original_ids)} original + {count} for each method.")
PY

download_one() {
  local relative="$1" url="$2" destination partial
  destination="$OUT/$relative"
  partial="$destination.part"
  mkdir -p "$(dirname "$destination")"
  if [[ -f "$destination" && -s "$destination" ]]; then
    echo "skip $relative"
    return 0
  fi
  echo "start $relative"
  if [[ -f "$partial" ]]; then
    curl --fail --retry 8 --retry-all-errors --continue-at - --output "$partial" "$url"
  else
    curl --fail --retry 8 --retry-all-errors --output "$partial" "$url"
  fi
  mv "$partial" "$destination"
  echo "done  $relative"
}
export -f download_one
export OUT

cut -f1,2 "$tasks" | xargs -r -n2 -P "$JOBS" bash -c 'download_one "$@"' _
echo "Completed: $(find "$OUT" -type f -name '*.mp4' | wc -l) videos"
