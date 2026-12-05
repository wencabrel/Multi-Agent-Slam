#!/bin/bash
# Phase 7: the killer-demo chain rebuilt from the raw bags, every stage a script of this repository (no scratch caches).
#   bag -> IMU extract -> Phase 6 odometry cache -> AHRS-pose cache -> gyro-bias-pose cache (+ field-of-view agents) -> killer demo (final pipeline, 4 pairs)
# usage (repo root): WORK=outputs/phase7/regenerate/work experiments/phase7/regenerate/scripts/run_chain.sh [stage ...]   stages: imu cache ahrs gyro fov demo   (default: all)
# Needs: data/super4dr_bag/<seq>/<seq>.bag, outputs/phase65/rio_<seq>_{ahrs,gyrobias}.npz (experiments/phase65/radar_inertial_odometry.py) and ref_<seq>.npz / night_to_day_*.npz (reference LiDAR odometry, register_night_to_day.py).
set -e
cd "$(dirname "$0")/../../../.."
export PYTHONNOUSERSITE=1 PYTHONPATH=.
unset PYTHONHOME
PY=${PY:-/home/wen/.local/share/mamba/envs/super4d/bin/python}
WORK=${WORK:-outputs/phase7/regenerate/work}
SEQS="canteen canteen_night library library_night"
STAGES=${*:-imu cache ahrs gyro fov demo}
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p "$WORK"
if has imu;   then for s in $SEQS; do $PY -I experiments/phase6/superdr_imu_extract.py --bag data/super4dr_bag/$s/$s.bag --seq $s --out $WORK/imu; done; fi
if has cache; then for s in $SEQS; do $PY experiments/phase6/superdr_odometry.py --repo . --seq $s --imu $WORK/imu --out $WORK/superdr; done; fi
if has ahrs;  then $PY experiments/phase65/make_ahrs_cache.py --repo . --src $WORK/superdr --out $WORK/superdr_ahrs --seq $SEQS --attitude ahrs_free; fi             # the free-velocity IMU-heading odometry (rio_<seq>_ahrs_free.npz); the unsuffixed rio_<seq>_ahrs.npz is overwritten by other variants
if has gyro;  then $PY experiments/phase65/make_ahrs_cache.py --repo . --src $WORK/superdr_ahrs --out $WORK/superdr_gyrovel2 --seq $SEQS --attitude gyrobias; fi
if has fov;   then for s in library canteen; do $PY experiments/phase65/fov_agents.py --repo . --src $WORK/superdr_ahrs --out $WORK/fov_vel2/$s --seq $s; done; fi
if has demo; then
  D="$WORK/final"
  $PY experiments/phase65/killer_demo.py --repo . --cache $WORK/superdr_gyrovel2 --day library --night library_night --accept multihyp --out $D/library_dn &
  $PY experiments/phase65/killer_demo.py --repo . --cache $WORK/superdr_gyrovel2 --day canteen --night canteen_night --accept multihyp --out $D/canteen_dn &
  $PY experiments/phase65/killer_demo.py --repo . --cache $WORK/fov_vel2/library --day library_A --night library_B --ref-day library --ref-night library --same-world --accept multihyp --out $D/fov_library &
  $PY experiments/phase65/killer_demo.py --repo . --cache $WORK/fov_vel2/canteen --day canteen_A --night canteen_B --ref-day canteen --ref-night canteen --same-world --accept multihyp --out $D/fov_canteen &
  wait
fi
