#!/usr/bin/env bash
# Prints the Super4DR self-collected bag download info per GUIDELINE.md §7.2.
# Ken downloads manually (Baidu Netdisk) — this script never fetches anything.
set -euo pipefail
cat <<'EOF'
Super4DR self-collected bag (PRIMARY, Baidu Netdisk, mainland-China friendly)

Link: https://pan.baidu.com/s/1e1JB2MattICLVnIKPLxJHg?pwd=jr8s
Code: jr8s

Contents: 8 daytime sequences (handheld, 15 Hz, ~500 pts/frame)
          + 2 nighttime sequences
          + 2 foggy sequences (Fog0, Fog1 — mobile robot platform)
Named locations: Gym, Building2, Parking2, Straight, Canteen, Library.

After downloading:
  1. Place the archive under data/super4dr_bag/ (gitignored).
  2. Give Ken's reported md5 of the archive to scripts/verify_dataset.py
     once confirmed (GUIDELINE.md §7.2 — not yet recorded).
  3. Convert with: python scripts/bag_to_npz.py --input <bag_dir> --output data/super4dr_bag/<sequence>/
EOF
