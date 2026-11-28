#!/usr/bin/env bash
# Phase 5 retrieval pipeline with Phase 2 refined NTU odometry (rio.py attitude filter).
# SNAIL sessions use the baseline p5_snail/radar_odometry.py output (unchanged).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P="env -u PYTHONPATH .venv/bin/python -I experiments/prototypes/p5_snail"
G="env -u PYTHONPATH PYTHONNOUSERSITE=1 F1_REG_HALF=100 /home/wen/.local/share/mamba/envs/super4d/bin/python -I experiments/prototypes/p5_snail"
N="snail_R_oculii snail_S_oculii snail_D_oculii ntu_loop1_oculii ntu_loop2_oculii ntu_loop3_oculii"
PS="snail_S_oculii:snail_D_oculii snail_R_oculii:snail_S_oculii snail_R_oculii:snail_D_oculii"
PN="ntu_loop2_oculii:ntu_loop3_oculii ntu_loop1_oculii:ntu_loop3_oculii ntu_loop3_oculii:ntu_loop1_oculii"
SELF="snail_S_oculii:snail_S_oculii snail_D_oculii:snail_D_oculii ntu_loop3_oculii:ntu_loop3_oculii ntu_loop1_oculii:ntu_loop1_oculii"
V=az30_rio_win150c100
log() { echo "[$(date +%T)] $* | free $(free -g | awk 'NR==2{print $7}') GB"; }
log "$V: builds"
for n in $N; do
  echo "$P/build_variants.py --repo . --cache outputs/p5_snail/cache/${n}_ro.npz --name $V --mode window --spacing 10 --half-window 150 --crop 100 --voxel 0.5 --min-azimuth 30"
done | xargs -P 2 -I{} bash -c '{} > /dev/null || echo "BUILD FAILED: {}"'
for n in $N; do [ -d "outputs/p5_snail/variants/$V/${n}_ro" ] && rm -rf "outputs/p5_snail/variants/$V/$n" && mv "outputs/p5_snail/variants/$V/${n}_ro" "outputs/p5_snail/variants/$V/$n"; done
$P/export_odometry.py --repo . --variant "$V" --sessions $N --source odom > /dev/null
log "$V: register"
$G/f1b_register.py --repo . --variant "$V" --pose-crop 25 --pairs $PS $PN $SELF > /dev/null
$G/f4_calibrate.py --repo . --variant "$V" --pairs $PS $PN > /dev/null
log "$V: refine"
$G/f10_refine.py --repo . --variant "$V" --pairs $PS $PN > /dev/null
$G/f10_refine.py --repo . --variant "$V" --wide --pairs $PS $PN > /dev/null
log "$V: verify"
$P/f2_verify.py --repo . --variant "$V" --calibrated --step 30 --w 3 --symmetric --refined --delta --pairs $PS $PN > /dev/null
$P/f2_verify.py --repo . --variant "$V" --calibrated --step 20 --w 4 --pool 10 --wide --local --pairs $PS $PN > /dev/null
$P/f16_consensus.py --repo . --variant "$V" --crop 25 --pairs $PS $PN > /dev/null
$P/f17_consensus.py --repo . --variant "$V" --crop 25 --pairs $PS $PN > /dev/null
$P/f18_consensus.py --repo . --variant "$V" --crop 25 --pairs $PS $PN > /dev/null
log "$V: RESULT"
for t in f11 f15 f16 f17 f18; do $G/evaluate_suite.py --repo . --variant "${V}_$t" --pairs $PS $PN 2>&1 | grep -v -i warn | cut -c1-200; done
log "ALL-DONE"
