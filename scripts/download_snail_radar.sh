#!/usr/bin/env bash
# SNAIL Radar (Huai et al., IJRR 2025; arXiv 2407.11705). Prints the OFFICIAL download
# locations only (https://snail-radar.github.io/). Manual download: the OneDrive share
# needs a browser (API returns 401 without login), Baidu needs the client.
# Do NOT use unofficial mirrors (e.g. a Google Drive folder named
# "snail_radar_indoor_dataset" is not linked from the official site).
set -euo pipefail
cat <<'EOF'
SNAIL Radar — official sources (https://snail-radar.github.io/):
  OneDrive : https://1drv.ms/f/c/60208caf9367dbb1/ErHbZ5OvjCAggGAHDQAAAAABCBUW1vutI7GYt95u7EB-Mg
  Baidu    : https://pan.baidu.com/s/1wLjt2fIn5EDescEgf3D7gQ   (extraction code / 提取码: 3141)
  License  : Open Database License (contents: Database Contents License)

Step 1 (small, do first): the trajectory folders only
  ref_trajs/   (TLS reference poses + X36D GNSS/INS poses, UTM 50R)
  full_trajs/  (full-length PGO trajectories, UTM 50R)
  -> place under data/snail_radar/{ref_trajs,full_trajs}/
  The Phase 1.5 overlap audit runs on these alone; download bags only for admitted pairs.

Step 2 (after the audit): zipped ROS1 bags for the admitted sequences
  Priority routes (repeated SUV runs, from the official table):
    iaf : 20231201/2, 20231201/3, 20231208/5, 20231213/2, 20231213/3,
          20240113/2 (ANTICLOCKWISE = reverse direction), 20240113/3, 20240116_eve/4
    if  : 20231208/4, 20231213/4, 20231213/5, 20240115/3, 20240116/5, 20240116_eve/5, 20240123/3
  -> place each under data/snail_radar/<date>/<dataN>.bag (own directory, untrusted data)
EOF
