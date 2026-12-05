#!/bin/bash
# Provenance copy of the launcher that produced outputs/phase7/ablation/ (2026-12-04); the odometry caches it reads (SCRATCH) were scratch-built and are NOT in the repository.
HERE=$(cd "$(dirname "$0")" && pwd)
for j in "no_vote library_dn" "no_vote fov_library" "tol30 library_dn" "tol30 fov_library" "ahrs library_dn"; do $HERE/abl_run.sh $j; done
