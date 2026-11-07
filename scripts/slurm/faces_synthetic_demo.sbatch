#!/bin/bash
#SBATCH --job-name=ffpp-faces-demo
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Dummy-data run of the face pipeline in node-local /tmp. DETECTOR=mtcnn uses a real-face
# test clip (skimage astronaut); DETECTOR=color_blob uses drawn synthetic faces.
# QA sheets are copied to docs/examples/ (small PNGs); everything else is deleted.
export STAGE=0   # tests use node-local /tmp only
source scripts/slurm/_env.sh
DETECTOR="${DETECTOR:-color_blob}"
WORK="$(mktemp -d /tmp/ffpp_faces_demo_${SLURM_JOB_ID:-x}_XXXX)"
trap 'rm -rf "$WORK"' EXIT
python scripts/make_synthetic_dataset.py --faces "$DETECTOR" --out "$WORK/FaceForensics"
python scripts/prepare_dataset.py all --config configs/synthetic_faces.yaml --root "$WORK/FaceForensics" \
       --out "$WORK/out" --log-dir "$WORK/logs"
python scripts/preprocess_faces.py all --config configs/synthetic_faces.yaml --root "$WORK/FaceForensics" \
       --out "$WORK/out" --log-dir "$WORK/logs" --vis-dir "$WORK/vis" --detector "$DETECTOR"
mkdir -p docs/examples
cp "$WORK/vis/crop_samples.png" "docs/examples/faces_${DETECTOR}_crop_samples.png"
[[ -f "$WORK/vis/failed_detections.png" ]] && cp "$WORK/vis/failed_detections.png" "docs/examples/faces_${DETECTOR}_failed.png"
cp "$WORK/out/faces/summary.json" "docs/examples/faces_${DETECTOR}_summary.json"
cp "$WORK/out/faces/failed_detections.csv" "docs/examples/faces_${DETECTOR}_failed_detections.csv"
python - "$WORK/out/faces/faces.parquet" "docs/examples/faces_${DETECTOR}_metadata_sample.csv" <<'PY'
import sys, pandas as pd
pd.read_parquet(sys.argv[1]).head(40).to_csv(sys.argv[2], index=False)
PY
ls -l docs/examples | grep faces_
