#!/bin/bash
# Phase 7: every odometry version used in the Phase 7 tables and figures, regenerated from the raw data, each in its OWN output folder so that no run can overwrite another
# (radar_inertial_odometry.py names its file rio_<seq>_<attitude>.npz, so the variants of one attitude share a name).
# usage (repo root): WORK=outputs/phase7/regenerate/work experiments/phase7/regenerate/scripts/run_odometry.sh <seq> [<seq> ...]
# Writes $WORK/rio/rio_<seq>_<tag>.npz with the tags the other Phase 7 scripts read from outputs/phase65/:
#   ahrs_free      IMU heading + free Doppler velocity                                  (--attitude ahrs --velocity free)
#   ahrs_vel       IMU heading + velocity prior, no pitch                               (--attitude ahrs --velocity prior)      used by the 'no heading fix' ablation
#   gyrobias_free  gyro heading chosen by held-out sharpness + free velocity            (--attitude gyrobias --velocity free --mount-tilt none)
#   gyrobias_vel   ... + velocity prior                                                 (--attitude gyrobias --velocity prior --mount-tilt none)
#   gyrobias       ... + mounting pitch = the final pipeline                            (--attitude gyrobias)
#   always         the bias fix applied always (the pipeline as committed before the held-out selection)   (--attitude gyrobias --heading bias)
#   ekf            the standard Doppler + IMU EKF baseline                              (experiments/phase65/radar_inertial_ekf.py)
set -e
cd "$(dirname "$0")/../../../.."
export PYTHONNOUSERSITE=1 PYTHONPATH=.
unset PYTHONHOME
PY=${PY:-/home/wen/.local/share/mamba/envs/super4d/bin/python}
WORK=${WORK:-outputs/phase7/regenerate/work}
R="$PY experiments/phase65/radar_inertial_odometry.py --repo ."
mkdir -p "$WORK/rio"
for s in "$@"; do
  T=$WORK/rio/tmp_$s; mkdir -p $T/ahrs_free $T/ahrs_vel $T/gyrobias_free $T/gyrobias_vel $T/gyrobias $T/always $T/ekf
  $R --seq $s --attitude ahrs --velocity free --out $T/ahrs_free > $T/ahrs_free.log 2>&1 &
  $R --seq $s --attitude ahrs --velocity prior --out $T/ahrs_vel > $T/ahrs_vel.log 2>&1 &
  $R --seq $s --attitude gyrobias --velocity free --mount-tilt none --out $T/gyrobias_free > $T/gyrobias_free.log 2>&1 &
  $R --seq $s --attitude gyrobias --velocity prior --mount-tilt none --out $T/gyrobias_vel > $T/gyrobias_vel.log 2>&1 &
  $R --seq $s --attitude gyrobias --out $T/gyrobias > $T/gyrobias.log 2>&1 &
  $R --seq $s --attitude gyrobias --heading bias --out $T/always > $T/always.log 2>&1 &
  $PY experiments/phase65/radar_inertial_ekf.py --repo . --seq $s --out $T/ekf > $T/ekf.log 2>&1 &
  wait
  cp $T/ahrs_free/rio_${s}_ahrs.npz $WORK/rio/rio_${s}_ahrs_free.npz;   cp $T/ahrs_vel/rio_${s}_ahrs.npz $WORK/rio/rio_${s}_ahrs_vel.npz
  cp $T/gyrobias_free/rio_${s}_gyrobias.npz $WORK/rio/rio_${s}_gyrobias_free.npz; cp $T/gyrobias_vel/rio_${s}_gyrobias.npz $WORK/rio/rio_${s}_gyrobias_vel.npz
  cp $T/gyrobias/rio_${s}_gyrobias.npz $WORK/rio/rio_${s}_gyrobias.npz;  cp $T/always/rio_${s}_gyrobias.npz $WORK/rio/rio_${s}_always.npz
  cp $T/ekf/rio_${s}_ekf.npz $WORK/rio/rio_${s}_ekf.npz
  echo "$s: odometry versions written to $WORK/rio"
done
