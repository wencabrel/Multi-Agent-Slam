#!/usr/bin/env bash
# Prints the Super4DR self-collected bag download info per GUIDELINE.md §7.2.
# Ken downloads manually (Baidu Netdisk) — this script never fetches anything.
set -euo pipefail
cat <<'EOF'
Super4DR self-collected bag (PRIMARY, Baidu Netdisk, mainland-China friendly)

Link: https://pan.baidu.com/s/1e1JB2MattICLVnIKPLxJHg?pwd=jr8s
Code: jr8s

Contents (public share, verified 2026-11-25): 10 handheld sequences, 15 Hz radar
          8 daytime: building1 building2 canteen gym library parking1 parking2 straight
          2 nighttime: canteen_night library_night
          Fog0/Fog1 (mobile robot, paper §V) are NOT published; the project proceeds without them.
          No reference trajectories in the bags.
Named locations: Gym, Building2, Parking2, Straight, Canteen, Library.

After downloading:
  1. Place each bag as data/super4dr_bag/<seq>/<seq>.bag (gitignored).
  2. Give Ken's reported md5 of the archive to scripts/verify_dataset.py
     once confirmed (GUIDELINE.md §7.2 — not yet recorded).
  3. Convert with: python scripts/bag_to_npz.py --input <bag_dir> --output data/super4dr_bag/<sequence>/
EOF
