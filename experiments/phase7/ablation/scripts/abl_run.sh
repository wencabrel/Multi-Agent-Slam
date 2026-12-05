#!/bin/bash
# Provenance copy of the launcher that produced outputs/phase7/ablation/ (2026-12-04); the odometry caches it reads (SCRATCH) were scratch-built and are NOT in the repository.
# usage: abl_run.sh <variant> <pair>   variant in: no_vote (Phase 6 rule) | tol30 (vote tolerance 30 m / 15 deg) | ahrs (IMU heading instead of the heading fix; day/night pairs only)
cd "$(dirname "$0")/../../../.."                      # the repository root
export PYTHONNOUSERSITE=1 PYTHONPATH=.
unset PYTHONHOME
SP=${SCRATCH:?set SCRATCH to the folder that holds the odometry caches (superdr_*, fov*, as built for these runs)}
PY=${PY:-/home/wen/.local/share/mamba/envs/super4d/bin/python}
V=$1; P=$2
case $V in
  no_vote) EXTRA="--accept phase6" ;;
  tol30)   EXTRA="--accept multihyp --vote-tol-m 30 --vote-tol-deg 15" ;;
  ahrs)    EXTRA="--accept multihyp" ;;
esac
case $P in
  library_dn) ARGS="--day library --night library_night"; CACHE=$SP/superdr_gyrobias ;;
  canteen_dn) ARGS="--day canteen --night canteen_night"; CACHE=$SP/superdr_gyrobias ;;
  fov_library) ARGS="--day library_A --night library_B --ref-day library --ref-night library --same-world"; CACHE=$SP/fov/library ;;
  fov_canteen) ARGS="--day canteen_A --night canteen_B --ref-day canteen --ref-night canteen --same-world"; CACHE=$SP/fov/canteen ;;
esac
[ "$V" = ahrs ] && CACHE=$SP/superdr_ahrs
if [ -n "$DRY" ]; then echo "$PY experiments/phase65/killer_demo.py --repo . --cache $CACHE $ARGS $EXTRA --out outputs/phase7/ablation/${V}_${P}"; exit 0; fi                       # DRY=1: print the command only
$PY experiments/phase65/killer_demo.py --repo . --cache $CACHE $ARGS $EXTRA --out outputs/phase7/ablation/${V}_${P} > outputs/phase7/ablation/${V}_${P}.log 2>&1
