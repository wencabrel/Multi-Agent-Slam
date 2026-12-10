# ConsensusMap

Multi-session, decentralized 4D-radar mapping: several radar sessions (or agents) of the same place are brought into one consistent map, without any overlap labels and with a very small message budget between sessions.

The pipeline, in one paragraph. A radar-inertial odometry turns each session into a trajectory and a static point map (Doppler ego-velocity, an IMU attitude, and a gyro heading whose bias is estimated from the sharpness of the map itself). Place retrieval and a geometry-only verification find where two sessions overlap, a consensus step places the sessions in one frame, and a drift-field fusion corrects the remaining drift. Map elements (clusters) can then be merged across sessions. Reference trajectories and LiDAR maps are used for scoring only, never by the method.

There is no hardware in this project: everything runs on public datasets.

## Examples

**Heading fix: ConsensusMap snaps the radar map onto the building walls.** A day session and a night session of the same canteen, drawn over the LiDAR reference (grey, used for scoring only). Top row: the standard IMU heading, where the radar walls smear and drift away from the reference. Bottom row: ConsensusMap, with the heading chosen by held-out map sharpness, where the radar walls land on the reference walls. The night session, which alone is the weakest, is brought onto the same walls, so the fused day and night map is sharper than either session alone. The right column zooms into the black box.

![ConsensusMap heading fix: canteen day and night before and after](outputs/phase65_gyrobias/before_after_canteen.png)

**Camera frame, depth and scene labels (map optimizer input).** NTU4DRadLM car park. Left: the camera image; middle: the estimated depth (purple near, red far); right: the labels used to separate ground from structures (sky orange, road green, building red). This is the image side of the Gaussian map optimizer.

![Camera frame, depth and scene labels from the NTU4DRadLM car park](outputs/phase3/recheck/frame_00700.jpg)

## Datasets

| name | role | where it comes from |
|---|---|---|
| NTU4DRadLM | primary: trajectories Garden, Nyl, Loop1, Loop2, Loop3, Cp (Oculii Eagle 4D radar, LiDAR, IMU) | `scripts/download_ntu4dradlm.sh` prints the address |
| Super4DR self-collected bag (recorded and released by the Super4DR authors, the paper we compare against) | primary: handheld sequences building1, building2, canteen, gym, library, parking1, parking2, straight, plus the night runs canteen_night and library_night | `scripts/download_super4dr_bag.sh` prints the address (Baidu Netdisk, manual download) |
| SNAIL-Radar | held-out second dataset for the fusion experiments (ARS548 and Oculii radars) | `scripts/download_snail_radar.sh` |
| VoD (View-of-Delft) | secondary, only for the front-end reproduction | `scripts/download_vod.sh` |
| TJ4DRadSet, Dual Radar | optional backups | `scripts/download_tj4dradset.sh`, `scripts/download_dual_radar.sh` |

The download scripts only print links and checksums; they never fetch anything. Datasets live under `data/` (git-ignored).

## Setup

```bash
bash setup.sh              # creates the conda environment (versions are pinned inside the script)
pip install -r requirements.txt
```

Everything is run from the repository root with `PYTHONPATH=.` (or `PYTHONPATH=. python ...`). Some scripts need the GPU environment; the setup script checks the CUDA build. If a script that imports `torch` fails with an unrelated user-site package error, run it with `env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=. python ...`.

## Getting the data ready

1. Download the datasets (see the table) and place them as `data/super4dr_bag/<sequence>/<sequence>.bag` and `data/ntu4dradlm/<trajectory>/...`.
2. Convert the rosbags:
   ```bash
   python -I scripts/bag_to_npz.py --input <sequence>.bag --output data/super4dr_bag/<sequence>/
   python -I scripts/bag_lidar_imu_to_npz.py --input data/super4dr_bag/<sequence>/<sequence>.bag --output data/super4dr_bag/<sequence>/lidar_imu.npz
   ```
3. Check a dataset: `python scripts/verify_dataset.py --dataset ntu4dradlm --data-root data/ntu4dradlm`.

## How to run

The experiments are organized by stage under `experiments/`; each script documents its own usage at the top of the file.

- **Odometry, one sequence:** `experiments/phase65/radar_inertial_odometry.py` (heading choice by held-out map sharpness is the default). The standard radar-inertial filter used as a baseline is `experiments/phase65/radar_inertial_ekf.py`.
- **Two-session fusion and the map score (day/night and pseudo-agent pairs):** `experiments/phase65/killer_demo.py`. Pseudo-agents are produced by `experiments/phase65/fov_agents.py` (azimuth sectors, or time chunks with `--span-a` and `--span-b`).
- **Map-element fusion and the ablations:** `experiments/phase7/map_fusion/scripts/element_fusion_eval.py`; the sensor-noise estimate used by the radar Fisher information is `experiments/phase7/map_fusion/scripts/fim_calibration.py`.
- **Descriptor comparisons (self-supervised, supervised, random pairs):** `experiments/phase5/train_cluster_descriptor_variants.py`.
- **Tables and figures:** `PYTHONPATH=. python experiments/phase7/analyze_results.py` rebuilds every table; `experiments/phase7/heading_selection/scripts/make_figures.sh` rebuilds the real-frame figures.
- **Everything, from raw data:** `experiments/phase7/regenerate/scripts/run_all.sh [odometry chain install tables figures]` runs the stages in dependency order. The odometry stage is long; the stages can be run one at a time.
- **Tests:** `PYTHONPATH=. python -m pytest tests -q`.

### Viewing the results in the browser

`core/visualization/realtime_viewer.py` serves a 3D viewer (three.js, no install step) that replays exported scenes: the radar map growing as the vehicle moves, the three stages (own frames, rigid placement, drift-field fusion) switchable at any time, the place matches between sessions, the error against the LiDAR reference, the camera frames, and the labelled boxes on TJ4DRadSet.

1. Export a scene (once per recording; outputs go under `outputs/viewer/<scene>/`):
   - two sessions, day and night: `python scripts/viewer/build_scene.py --help`, then `python scripts/viewer/add_ref_birth.py outputs/viewer/<scene>` so the LiDAR map is revealed along the route instead of being shown whole;
   - one recording: `python scripts/viewer/build_single.py --repo . --seq <sequence> --out outputs/viewer/<scene>`;
   - three sessions fused (NTU4DRadLM loops, SNAIL R/S/D): `python scripts/viewer/build_multi.py --repo . --dataset ntu|snail --out outputs/viewer/<scene>`;
   - TJ4DRadSet sequence: `python scripts/viewer/build_tj4d.py --help`.
   Run the exporters with the `super4d` environment and `PYTHONPATH=.`.
2. Serve a scene or a folder of scenes: `PYTHONPATH=. python core/visualization/realtime_viewer.py --scene outputs/viewer --port 8765`.
3. Open `http://127.0.0.1:8765/`. A folder of scenes gives a dropdown in the header; `?scene=<name>` opens one directly. Space plays or pauses, the arrow keys seek, keys 1 to 5 change the camera.

The replay is of recorded runs streamed from exported files; it is not a live connection to a sensor. Browser test of every panel: `node tests/viewer_e2e/viewer_e2e.mjs` (needs `puppeteer-core` and Chrome).

Reference trajectories (LiDAR odometry) are produced once by `experiments/phase65/reference_lidar_odometry.py` and, for night sessions, `experiments/phase65/register_night_to_day.py`; they are inputs of the scoring only.

## Repository layout

```
4D-Super/                 (repository folder; the project is called ConsensusMap)
├── GUIDELINE.md            build plan and rules (the single source of truth)
├── LOG.md                  history of the work
├── UPSTREAM_PINS.md        pinned upstream commits
├── setup.sh, requirements.txt, pyproject.toml
├── core/                   our implementation, one subpackage per stage
│   ├── radar/              preprocessing, Doppler, encoder, ego-motion, losses
│   ├── clusters/           per-frame and persistent clusters
│   ├── descriptors/        cluster descriptor, pooling, place recognition, cycle mining, triplet loss
│   ├── fusion/             cluster matching and cluster-level fusion
│   ├── uncertainty/        radar Fisher information, persistence weight, uncertainty propagation
│   ├── consensus/          pose placement, drift-field fusion, trajectory optimisation, distributed solver, variance components
│   ├── map_optimizer/      Gaussian map: geometry, growth, dense seeds, consistency, pose refinement
│   ├── rendering/          image-based rendering and refinement
│   ├── comm/               message payloads and a simulated channel (bandwidth accounting)
│   ├── geom/               field-of-view overlap and trajectory-overlap tools
│   ├── pipeline/           datasets, loaders, session node
│   ├── visualization/, utils/
│   └── types.py
├── adapters/               glue to upstream repositories
├── experiments/            entry-point scripts, grouped by stage
│   ├── front_end/          reproduction of the radar front end
│   ├── phase3/ phase4/     map optimizer and single-session pipeline
│   ├── phase5/             descriptors, cluster association, place level tests
│   ├── phase6/             multi-session fusion, distributed solver, map and bandwidth evaluation
│   ├── phase65/            odometry, pseudo-agents, two-session demo, reference trajectories
│   ├── phase7/             tables, figures, ablations, regeneration chain
│   │   ├── heading_selection/scripts/   held-out heading selection, independent-dataset conversion, bootstrap
│   │   ├── map_fusion/scripts/          map-element fusion and the Fisher-information calibration
│   │   ├── ablation/scripts, ablation2/scripts   launchers of the ablation runs
│   │   └── regenerate/scripts/          one-command regeneration and comparison tools
│   └── configs/, prototypes/
├── scripts/                dataset download, verification and conversion
├── tests/                  unit, property and smoke tests
├── docs/
│   ├── design/             one design document per core module
│   ├── decisions/          architecture decision records
│   └── paper_notes/        equation transcriptions
├── data/                   datasets (git-ignored)
├── outputs/                results and figures (git-ignored)
└── extracted/              read-only upstream clones (git-ignored)
```

## Rules of the repository

- Every core module has a design document in `docs/design/` before it is written.
- No reference trajectory or overlap label enters the method; they are used for scoring only.
- Every number in a table comes from a script with fixed random seeds; one script regenerates the tables.
- Results, figures and logs are not committed.

See `GUIDELINE.md` for the full plan and `LOG.md` for the history.
