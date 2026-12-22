"""E2-g on the frozen Super4DR pairs (no refitting): standard vs longitudinal-only scale, with and without the E3 anchor."""

import json
import numpy as np
from common import meta, run_dir
from e3_frozen import load_pairs, solve_pair, score

if __name__ == "__main__":
    pairs = load_pairs()
    out = run_dir("E2g/frozen_superdr")
    cfgs = [
        ("placement_only", None, None),
        ("standard", False, None),
        ("longitudinal", True, None),
        ("standard+anchor1m", False, (1.0, np.radians(0.5), 1)),
        ("longitudinal+anchor1m", True, (1.0, np.radians(0.5), 1)),
        ("standard+anchor3m", False, (3.0, np.radians(0.5), 1)),
        ("longitudinal+anchor3m", True, (3.0, np.radians(0.5), 1)),
    ]
    rows = []
    for lab, lo, anc in cfgs:
        per = []
        for pr in pairs:
            if lab == "placement_only":
                a, m = score(pr, pr["placed"])
                per.append(dict(pair=pr["pair"], ate=a, mean=m))
                continue
            P, d, E = solve_pair(pr, anc, long_only=lo)
            a, m = score(pr, P)
            per.append(
                dict(
                    pair=pr["pair"],
                    ate=a,
                    mean=m,
                    kept=int((d["edge_weights"] > 0.5).sum()),
                    edges=len(E),
                    status=d["stages"][-1]["status"],
                )
            )
        rows.append(
            dict(label=lab, pairs=per, mean_over_pairs=float(np.mean([p["mean"] for p in per])))
        )
        print(
            lab,
            [round(p["mean"], 3) for p in per],
            round(rows[-1]["mean_over_pairs"], 3),
            flush=True,
        )
    (out / "frozen.json").write_text(json.dumps(rows, indent=2, default=float))
    (out / "meta.json").write_text(json.dumps(meta(), indent=2))
