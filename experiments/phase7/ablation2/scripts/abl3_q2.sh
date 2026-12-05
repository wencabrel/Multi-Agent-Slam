#!/bin/bash
# Provenance copy of the launcher that produced outputs/phase7/ablation2/ (2026-12-04); the odometry caches it reads (SCRATCH) were scratch-built and are NOT in the repository.
HERE=$(cd "$(dirname "$0")" && pwd)
for j in "no_vote canteen_dn" "no_vote fov_canteen" "tol30 canteen_dn" "tol30 fov_canteen" "world canteen_dn" "world fov_canteen" "ahrs canteen_dn"; do $HERE/abl3_run.sh $j; done
