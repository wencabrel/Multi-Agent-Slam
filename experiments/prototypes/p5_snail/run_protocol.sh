#!/usr/bin/env bash
# Caveat-closure protocol (docs/design/p5_snail_prototype.md). Runs the full pre-registered grid.
# Pose side (build_variants) uses the .venv; descriptors/eval run in super4d (GPU torch).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
V="env -u PYTHONPATH .venv/bin/python -I experiments/prototypes/p5_snail"
G="env -u PYTHONPATH PYTHONNOUSERSITE=1 /home/wen/.local/share/mamba/envs/super4d/bin/python -I experiments/prototypes/p5_snail"
C=outputs/p5_snail/cache

build() {  # name, cache-stem, args...
  local name=$1 stem=$2; shift 2
  $V/build_variants.py --repo . --cache "$C/$stem.npz" --name "$name" "$@"
}

SNAIL_O="snail_R_oculii snail_S_oculii snail_D_oculii"
SNAIL_A="snail_R_ars548 snail_S_ars548 snail_D_ars548"
NTU="ntu_loop1_oculii ntu_loop2_oculii ntu_loop3_oculii"
P_O="snail_S_oculii:snail_D_oculii snail_R_oculii:snail_S_oculii snail_R_oculii:snail_D_oculii"
P_A="snail_S_ars548:snail_D_ars548 snail_R_ars548:snail_S_ars548 snail_R_ars548:snail_D_ars548"
P_N="ntu_loop2_oculii:ntu_loop3_oculii ntu_loop1_oculii:ntu_loop3_oculii ntu_loop3_oculii:ntu_loop1_oculii"

# main (protocol default) + Hilger-faithful causal submaps, for every sensor/dataset
for s in $SNAIL_O $SNAIL_A $NTU; do
  build main "$s" --mode window --spacing 10 --half-window 25 --crop 50 --voxel 0.5
  build hilger "$s" --mode causal --spacing 3 --crop 50 --voxel 1.0 --cap 20 --lookback 150
done
# C3 submap-size sensitivity (SNAIL Oculii)
for s in $SNAIL_O; do
  build win50 "$s" --mode window --spacing 10 --half-window 50 --crop 50 --voxel 0.5
  build crop100 "$s" --mode window --spacing 10 --half-window 25 --crop 100 --voxel 0.5
done

for v in main hilger; do
  $G/describe_suite.py --repo . --variant "$v" --pairs $P_O $P_A $P_N
  $G/evaluate_suite.py --repo . --variant "$v" --pairs $P_O $P_A $P_N
done
$G/describe_suite.py --repo . --variant win50 --pairs $P_O
$G/evaluate_suite.py --repo . --variant win50 --pairs $P_O
$G/describe_suite.py --repo . --variant crop100 --crop 100 --pairs $P_O
$G/evaluate_suite.py --repo . --variant crop100 --pairs $P_O
echo PROTOCOL-DONE
