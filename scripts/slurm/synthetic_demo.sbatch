#!/bin/bash
#SBATCH --job-name=ffpp-synth-demo
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%j.out
# Runs the full preparation pipeline on a synthetic tree in node-local /tmp and
# copies the resulting example tables to docs/examples/. The tree is deleted afterwards.
export STAGE=0   # tests use node-local /tmp only
source scripts/slurm/_env.sh
WORK="$(mktemp -d /tmp/ffpp_demo_${SLURM_JOB_ID:-x}_XXXX)"
trap 'rm -rf "$WORK"' EXIT
python scripts/make_synthetic_dataset.py --out "$WORK/FaceForensics"
python scripts/prepare_dataset.py all --config configs/synthetic.yaml --root "$WORK/FaceForensics" \
       --out "$WORK/out" --log-dir "$WORK/logs"
mkdir -p docs/examples
cp "$WORK/out/inventory/files.csv"           docs/examples/sample_inventory_files.csv
cp "$WORK/out/inventory/issues.csv"          docs/examples/sample_inventory_issues.csv
cp "$WORK/out/metadata/pairs_annotated.csv"  docs/examples/sample_pairs_annotated.csv
cp "$WORK/out/metadata/video_metadata.csv"   docs/examples/sample_video_metadata.csv
cp "$WORK/out/sampling/frame_manifest.csv"   docs/examples/sample_frame_manifest.csv
cp "$WORK/out/sampling/sampling_groups.csv"  docs/examples/sample_sampling_groups.csv
ls -l docs/examples
