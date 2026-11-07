#!/bin/bash
#SBATCH --job-name=ffpp-compression-study
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# Full compression study with ONE configuration (identical preprocessing and feature definitions at every
# level): prepare -> faces -> 4 branches -> statistics -> experiments. Each step is restartable.
# Levels not on disk are excluded and recorded (scripts/experiments.py availability / controls).
source scripts/slurm/_env.sh
CONFIG="${CONFIG:-configs/compression_study.yaml}"
python scripts/experiments.py availability --config "$CONFIG"
python scripts/prepare_dataset.py all --config "$CONFIG"
python scripts/preprocess_faces.py all --config "$CONFIG"
for b in wavelet spatial resampling colour; do python "scripts/${b}_analysis.py" all --config "$CONFIG"; done
python scripts/statistical_analysis.py all --config "$CONFIG"
python scripts/experiments.py all --config "$CONFIG"
