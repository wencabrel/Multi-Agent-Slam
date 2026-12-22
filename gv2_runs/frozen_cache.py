"""Rebuild the three frozen Super4DR route pairs exactly as standalone_eval/central_backend_audit/frozen_routes.py (same frontend, same seeds, no refitting),
but SAVE the placed poses / selected edges / times / references so that E3-3 and E4 can run any backend on them.  Output: gv2_runs/cache/frozen_pairs.pkl"""

import os
import pickle
import sys
from pathlib import Path

AUD = Path("/home/wen/Desktop/4D-Super/standalone_eval/central_backend_audit")
sys.path.insert(0, str(AUD))
sys.path.insert(0, "/home/wen/Desktop/4D-Super")
os.chdir(AUD)
import numpy as np
import frozen_routes as fr
from prepare_snail import load_geometry, normalise, ring, windows_points


def main():
    sessions = [fr.session(n) for n in fr.NAMES]
    geometry = load_geometry()
    out = []
    for a, b in fr.PAIRS:
        hyp = []
        for ia, ib in ((a, b), (b, a)):
            sa, sb = sessions[ia], sessions[ib]
            fa = normalise(np.stack([ring(w) for w in windows_points(sa, 512)]))
            fb = normalise(np.stack([ring(w) for w in windows_points(sb, 512)]))
            dist = 1.0 - fa @ fb.T
            local = 0 if ia == a else 1
            other = 1 - local
            found = fr.candidates(windows_points(sa, 128), windows_points(sb, 128), dist, geometry)
            hyp.extend((other, int(k), local, int(q), z, sc) for q, k, z, sc in found)
        poses = [sessions[a]["pose"].copy(), sessions[b]["pose"].copy()]
        placed, support, selected = fr.place_by_votes(poses, hyp)
        refs, valids = zip(
            *(fr.reference(n, sessions[i]["t"]) for i, n in zip((a, b), (fr.NAMES[a], fr.NAMES[b])))
        )
        out.append(
            dict(
                pair=(fr.NAMES[a], fr.NAMES[b]),
                support=support,
                hypotheses=len(hyp),
                poses=poses,
                placed=placed,
                selected=[tuple(e[:5]) for e in selected],
                times=[sessions[a]["t"], sessions[b]["t"]],
                refs=list(refs),
                valids=list(valids),
            )
        )
        print(fr.NAMES[a], fr.NAMES[b], "support", support, flush=True)
    d = Path("/home/wen/Desktop/4D-Super/gv2_runs/cache")
    d.mkdir(exist_ok=True)
    pickle.dump(out, open(d / "frozen_pairs.pkl", "wb"))


if __name__ == "__main__":
    main()
