"""Per-session placed radar maps for library day / night: BEFORE (Phase 6 rule, forced at support 6) and AFTER (vote + local field), same alignment as killer_demo.  Saved for experiments/phase65/figure_library_before_after.py.
usage (torch env, repo root): PYTHONPATH=. python experiments/phase65/library_sessions_maps.py <cache dir with superdr_library_ro.npz and superdr_library_night_ro.npz (gyro-bias poses)>"""
import sys, importlib.util
import numpy as np
from pathlib import Path
sys.path.insert(0, "experiments/phase65"); sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("kd", "experiments/phase65/killer_demo.py"); kd = importlib.util.module_from_spec(spec); spec.loader.exec_module(kd)
repo = Path(".").resolve(); cache = Path(sys.argv[1]); day, night = "library", "library_night"
to_day, reg = kd.night_to_day_per_scan(repo, night)
out = {}
for tag, kw in (("before", dict(accept="consensus", min_support=6)), ("after", dict(accept="multihyp", local_field=True))):
    SA, SB, Pb, Pf, info = kd.fuse_pair(cache, day, night, **kw)
    refA = kd.ref_pose_at(repo, day, SA["frames"]["t"]); refB = kd.ref_pose_at(repo, night, SB["frames"]["t"], to_day)
    gA, gB = kd.frame_transforms(SA, Pf[0]), kd.frame_transforms(SB, Pf[1])
    wa, pa = kd.radar_world(SA, gA); wb, pb = kd.radar_world(SB, gB)
    R, t = kd.umeyama2d(np.concatenate([pa, pb]), np.concatenate([refA[:, :2], refB[:, :2]]))
    out[f"{tag}_day"] = kd.voxels(kd.apply(R, t, wa)); out[f"{tag}_night"] = kd.voxels(kd.apply(R, t, wb))
    out[f"{tag}_night_path"] = kd.apply(R, t, pb); out[f"{tag}_day_path"] = kd.apply(R, t, pa)
    print(tag, info.get("placement_support_edges"), flush=True)
np.savez("outputs/phase65_persession_local/library_sessions_maps.npz", **out)
print("saved")
