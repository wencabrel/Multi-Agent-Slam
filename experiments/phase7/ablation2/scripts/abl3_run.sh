#!/bin/bash
# Provenance copy of the launcher that produced outputs/phase7/ablation2/ (2026-12-04); the odometry caches it reads (SCRATCH) were scratch-built and are NOT in the repository.
# usage: abl3_run.sh <variant> <pair>   variants: no_vote | tol30 | world | ahrs (day/night only); caches built with the velocity prior
cd "$(dirname "$0")/../../../.."                      # the repository root
export PYTHONNOUSERSITE=1 PYTHONPATH=.
unset PYTHONHOME
SP=${SCRATCH:?set SCRATCH to the folder that holds the odometry caches (superdr_*, fov*, as built for these runs)}
PY=${PY:-/home/wen/.local/share/mamba/envs/super4d/bin/python}
V=$1; P=$2
case $V in
  no_vote) EXTRA="--accept phase6" ;;
  tol30)   EXTRA="--accept multihyp --vote-tol-m 30 --vote-tol-deg 15" ;;
  world)   EXTRA="--accept multihyp --world-field" ;;
  ahrs)    EXTRA="--accept multihyp" ;;
esac
case $P in
  library_dn) ARGS="--day library --night library_night"; CACHE=$SP/superdr_gyrovel2 ;;
  canteen_dn) ARGS="--day canteen --night canteen_night"; CACHE=$SP/superdr_gyrovel2 ;;
  fov_library) ARGS="--day library_A --night library_B --ref-day library --ref-night library --same-world"; CACHE=$SP/fov_vel2/library ;;
  fov_canteen) ARGS="--day canteen_A --night canteen_B --ref-day canteen --ref-night canteen --same-world"; CACHE=$SP/fov_vel2/canteen ;;
esac
[ "$V" = ahrs ] && CACHE=$SP/superdr_ahrsvel
if [ -n "$DRY" ]; then echo "$PY experiments/phase65/killer_demo.py --repo . --cache $CACHE $ARGS $EXTRA --out outputs/phase7/ablation2/${V}_${P}"; exit 0; fi                       # DRY=1: print the command only
$PY experiments/phase65/killer_demo.py --repo . --cache $CACHE $ARGS $EXTRA --out outputs/phase7/ablation2/${V}_${P} > outputs/phase7/ablation2/${V}_${P}.log 2>&1
