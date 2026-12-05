#!/bin/bash
# Phase 7: the six real-frame before / after figures of the heading selection (outputs/phase7/heading_selection/figures/).
# usage (repo root): experiments/phase7/heading_selection/scripts/make_figures.sh [seq ...]     default: building1 gym parking1 ntu_cp ntu_garden ntu_loop3
# Needs outputs/phase65/rio_<seq>_{ahrs_free,always,gyrobias}.npz (regenerate with experiments/phase7/regenerate/scripts/run_odometry.sh), the LiDAR reference (ref_<seq>.npz; the NTU ones from convert_ntu_lidar.py).
# Frames at fixed fractions of the run: 0.5 / 0.9, garden 0.3 / 0.6 (its LiDAR reference covers only the first 286 s of the 401 s of radar).
set -e
cd "$(dirname "$0")/../../../.."
export PYTHONNOUSERSITE=1 PYTHONPATH=.
unset PYTHONHOME
PY=${PY:-/home/wen/.local/share/mamba/envs/super4d/bin/python}
S=experiments/phase7/heading_selection/scripts
C=${CACHES:-outputs/phase7/heading_selection/work/caches}
SEQS=${*:-building1 gym parking1 ntu_cp ntu_garden ntu_loop3}
$PY $S/build_caches.py --seq $SEQS --out $C
for s in $SEQS; do
  FR=""; [ "$s" = ntu_garden ] && FR="--fractions 0.3 0.6"
  $PY $S/figure_fix_frame.py --seq $s $FR --cache-orig $C/orig --cache-committed $C/committed --cache-now $C/now --committed-rio outputs/phase65/rio_${s}_always.npz &
done
wait
