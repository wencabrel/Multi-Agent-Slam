"""Phase 6.5 figure: before / after the heading fix on the real canteen day + night data (run from the repo root with outputs/phase65_superdr_ahrs and outputs/phase65_gyrobias from killer_demo.py): radar maps over the LiDAR reference, poses from the earlier teaser (IMU heading) vs the heading fix.  Same data, same reference, same fusion code."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = {"BEFORE (IMU heading)": "outputs/phase65_superdr_ahrs", "AFTER (heading fix)": "outputs/phase65_gyrobias"}
CX, CY, HALF = 115.0, -125.0, 35.0                      # zoom window: fixed around the star of the earlier teaser (no search for a flattering window)
fig, axs = plt.subplots(2, 4, figsize=(21, 11.5))
for r, (label, d) in enumerate(SRC.items()):
    Z = np.load(f"{d}/killer_demo_canteen__canteen_night_maps.npz")
    J = json.load(open(f"{d}/killer_demo_canteen__canteen_night.json"))
    ref, cover = Z["ref"], Z["cover_union"]
    F = {k.split(":")[0]: v["tau1.0"] for k, v in J["fscore"]["union"].items()}
    ate = J["ate_m"]["odometry (each session aligned to its own reference)"]
    fused_key = [k for k in Z.files if k.startswith("fused")][0]
    panels = [("canteen_alone", "DAY radar alone", "tab:orange", F["canteen alone"], ate["canteen"]), ("canteen_night_alone", "NIGHT radar alone", "tab:blue", F["canteen_night alone"], ate["canteen_night"]),
              (fused_key, "FUSED day + night", "tab:green", F["fused"], None)]
    lim = [ref[cover, 0].min() - 10, ref[cover, 0].max() + 10, ref[cover, 1].min() - 10, ref[cover, 1].max() + 10]
    for c, (key, name, col, f, a) in enumerate(panels):
        ax = axs[r, c]
        ax.scatter(ref[cover, 0], ref[cover, 1], s=1.0, c="0.75", linewidths=0)
        ax.scatter(Z[key][:, 0], Z[key][:, 1], s=1.5, c=col, linewidths=0)
        ax.add_patch(plt.Rectangle((CX - HALF, CY - HALF), 2 * HALF, 2 * HALF, fill=False, ec="k", lw=1.2))
        ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect("equal"); ax.grid(alpha=0.25)
        ax.set_title(f"{name}\nF@1 m {f['fscore']:.3f}  (precision {f['precision']:.2f}, recall {f['recall']:.2f})" + (f"\ntrajectory error {a:.1f} m" if a is not None else "\n"), fontsize=10)
    ax = axs[r, 3]                                       # zoom on the DAY radar alone, same window in both rows
    m = (abs(ref[:, 0] - CX) < HALF) & (abs(ref[:, 1] - CY) < HALF)
    ax.scatter(ref[m, 0], ref[m, 1], s=18, c="0.65", linewidths=0, label="LiDAR reference")
    P = Z["canteen_alone"]; pm = (abs(P[:, 0] - CX) < HALF) & (abs(P[:, 1] - CY) < HALF)
    ax.scatter(P[pm, 0], P[pm, 1], s=18, c="tab:orange", linewidths=0, label="day radar alone")
    ax.set_xlim(CX - HALF, CX + HALF); ax.set_ylim(CY - HALF, CY + HALF); ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.legend(loc="upper right", fontsize=9)
    ax.set_title("zoom (black box), 70 m x 70 m", fontsize=11)
    axs[r, 0].set_ylabel(label, fontsize=12, fontweight="bold")
fig.suptitle("Super4DR canteen day + night, real data, scored against the LiDAR reference: before and after the heading fix", fontsize=15, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig("outputs/phase65_gyrobias/before_after_canteen.png", dpi=80)
print("saved")
