#!/usr/bin/env bash
# Limit 1 (real odometry), F7 (floor gate), and both — sequential, memory-bounded (VS Code crash 2026-11-25).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1  # tiny 3x3 solves: no thread spin
P="env -u PYTHONPATH .venv/bin/python -I experiments/prototypes/p5_snail"
G="env -u PYTHONPATH PYTHONNOUSERSITE=1 F1_REG_HALF=100 /home/wen/.local/share/mamba/envs/super4d/bin/python -I experiments/prototypes/p5_snail"
N="snail_R_oculii snail_S_oculii snail_D_oculii ntu_loop1_oculii ntu_loop2_oculii ntu_loop3_oculii"
PS="snail_S_oculii:snail_D_oculii snail_R_oculii:snail_S_oculii snail_R_oculii:snail_D_oculii"
PN="ntu_loop2_oculii:ntu_loop3_oculii ntu_loop1_oculii:ntu_loop3_oculii ntu_loop3_oculii:ntu_loop1_oculii"
SELF="snail_S_oculii:snail_S_oculii snail_D_oculii:snail_D_oculii ntu_loop3_oculii:ntu_loop3_oculii ntu_loop1_oculii:ntu_loop1_oculii"
log() { echo "[$(date +%T)] $* | free $(free -g | awk 'NR==2{print $7}') GB"; }
declare -A FLOOR=([snail_R_oculii]=-1.96 [snail_S_oculii]=-2.01 [snail_D_oculii]=-2.01 [ntu_loop1_oculii]=-1.41 [ntu_loop2_oculii]=-1.41 [ntu_loop3_oculii]=-1.41)

pipeline() {  # variant, cache suffix ("" oracle | "_ro"), gate (0|1), odometry source (gt|odom)
  local v=$1 suf=$2 gate=$3 src=$4
  log "pipeline $v: builds"
  for n in $N; do
    local mz=""; [ "$gate" = 1 ] && mz="--min-z ${FLOOR[$n]}"
    echo "$P/build_variants.py --repo . --cache outputs/p5_snail/cache/${n}${suf}.npz --name $v --mode window --spacing 10 --half-window 150 --crop 100 --voxel 0.5 $mz"
  done | xargs -P 2 -I{} bash -c '{} > /dev/null || echo "BUILD FAILED: {}"'
  if [ -n "$suf" ]; then for n in $N; do [ -d "outputs/p5_snail/variants/$v/${n}${suf}" ] && rm -rf "outputs/p5_snail/variants/$v/$n" && mv "outputs/p5_snail/variants/$v/${n}${suf}" "outputs/p5_snail/variants/$v/$n"; done; fi
  $P/export_odometry.py --repo . --variant "$v" --sessions $N --source "$src" > /dev/null
  log "pipeline $v: register"
  $G/f1b_register.py --repo . --variant "$v" --pairs $PS $PN $SELF > /dev/null
  $G/f4_calibrate.py --repo . --variant "$v" --pairs $PS $PN > /dev/null
  $P/f2_verify.py --repo . --variant "$v" --calibrated --step 30 --w 3 --pairs $PS $PN > /dev/null
  log "pipeline $v: RESULT"
  $G/evaluate_suite.py --repo . --variant "${v}_f6" --pairs $PS $PN 2>&1 | grep -v -i warn | cut -c1-200
}

MODE=${1:-all}  # all | ro (real-odometry pipeline only; odometry + caches already built)
if [ "$MODE" = all ]; then
log "SNAIL odometry (one at a time)"
for r in R S D; do $P/radar_odometry.py --repo . snail --role $r | cut -c1-220; log "odometry $r done"; done
log "odometry caches"
for n in $N; do echo "$P/make_odom_cache.py --repo . --name $n"; done | xargs -P 2 -I{} bash -c '{} > /dev/null || echo "CACHE FAILED: {}"'
log "ODOMETRY DRIFT"; $P/odometry_drift.py --repo . --names $N
fi
pipeline ro_win150c100 _ro 0 odom      # Limit 1: real odometry, no gate
if [ "$MODE" = all ]; then
pipeline f7_win150c100 "" 1 gt         # F7: floor gate, oracle odometry (2026-11-25: no gain -> rof7 dropped)
fi
log "ALL-DONE"
