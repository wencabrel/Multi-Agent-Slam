#!/bin/bash
# Phase 7: every table and figure from the raw data, in the order the stages depend on each other.  Each stage is a script of this repository and each was run and checked on its own
# (outputs/phase7/regenerate/results/*_compare.txt); this wrapper itself has NOT been run end to end in one go (the odometry stage alone takes about an hour on 16 sequences).
# usage (repo root): experiments/phase7/regenerate/scripts/run_all.sh [stage ...]    stages: odometry chain install tables figures     (default: all, in this order)
# Needs the raw data (data/super4dr_bag/<seq>/<seq>.bag, data/ntu4dradlm/...), the LiDAR references (outputs/phase65/ref_<seq>.npz and night_to_day_*.npz: reference_lidar_odometry.py, register_night_to_day.py),
# and for the NTU sequences convert_ntu.py / convert_ntu_lidar.py.  The ablation runs (outputs/phase7/ablation*, final, velprior) are rebuilt by experiments/phase7/ablation*/scripts (they need the caches of $SCRATCH).
set -e
cd "$(dirname "$0")/../../../.."
export WORK=${WORK:-outputs/phase7/regenerate/work}
H=experiments/phase7/regenerate/scripts
S4="canteen canteen_night library library_night building1 building2 gym parking1 parking2 straight"
NTU="ntu_cp ntu_garden ntu_nyl ntu_loop1 ntu_loop2 ntu_loop3"
STAGES=${*:-odometry chain install tables figures}
has() { [[ " $STAGES " == *" $1 "* ]]; }
PYENV="env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=."
PY=${PY:-/home/wen/.local/share/mamba/envs/super4d/bin/python}
if has odometry; then $H/run_odometry.sh $S4 $NTU; $PYENV $PY $H/compare_odometry.py --work $WORK --seq $S4 $NTU; fi
if has chain;    then $H/run_chain.sh; fi
if has install;  then $PYENV $PY $H/install_regenerated.py --work $WORK --seq $S4 $NTU; fi
if has tables;   then $PYENV $PY experiments/phase7/analyze_results.py; fi
if has figures;  then experiments/phase7/heading_selection/scripts/make_figures.sh; fi
