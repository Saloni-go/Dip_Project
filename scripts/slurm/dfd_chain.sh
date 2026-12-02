#!/bin/bash
# Cross-dataset study (DFD, configs/dfd50.yaml) as a SLURM dependency chain. Run on the login node, repo root.
# Data and results live in $HOME/dip_dfd (STORE), because the /share1 file quota is full.
#   bash scripts/slurm/dfd_chain.sh            (after: python scripts/prepare_dfd.py --out ~/dip_dfd/data/DFD)
# Chain: validate (inventory + metadata + frame map + manifest + download check) -> faces
#        -> {wavelet, spatial, resampling, colour} -> statistics -> combination (within DFD)
#        -> cross_dataset (FF++ <-> DFD; scripts/slurm/cross_dataset.sbatch)
set -euo pipefail
export CONFIG=configs/dfd50.yaml STORE="${STORE:-$HOME/dip_dfd}" NEED_GB="${NEED_GB:-10}"
sub() { sbatch --parsable ${EXCLUDE_NODES:+--exclude=$EXCLUDE_NODES} --job-name="$1" ${3:+--dependency=afterok:$3} \
          --export=ALL,STEP=all${4:+,$4} "$2"; }
# The validation job exits 1 whenever a pair is unusable (DFD: target 037, whose fake has only 29 frames, cannot
# give 32 matched frames); its outputs are still written. AFTER=<job id> | SKIP_VALIDATE=1 resumes from faces.
if [[ "${SKIP_VALIDATE:-0}" == "1" ]]; then
  v="${AFTER:-}"
else
  v=$(sub dfd-validate scripts/slurm/validate_pilot.sbatch "" "MANIFEST=data/DFD/server_manifest.tsv")
fi
f=$(sub dfd-faces scripts/slurm/preprocess_faces.sbatch "$v")
w=$(sub dfd-wavelet scripts/slurm/wavelet_analysis.sbatch "$f")
s=$(sub dfd-spatial scripts/slurm/spatial_analysis.sbatch "$f")
r=$(sub dfd-resampling scripts/slurm/resampling_analysis.sbatch "$f")
c=$(sub dfd-colour scripts/slurm/colour_analysis.sbatch "$f")
st=$(sub dfd-stats scripts/slurm/statistical_analysis.sbatch "$w:$s:$r:$c")
cb=$(sub dfd-combination scripts/slurm/combination.sbatch "$st")
x=$(sub dfd-cross scripts/slurm/cross_dataset.sbatch "$cb")
echo "validate=$v faces=$f wavelet=$w spatial=$s resampling=$r colour=$c stats=$st combination=$cb cross=$x"
