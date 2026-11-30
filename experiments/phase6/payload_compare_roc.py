"""Phase 6: constraint-level comparison of persistent clusters vs raw points at equal bytes, independent of the pose-graph solver (reference only for correctness).

For every query keyframe of every ordered pair, the best candidate's relative pose T (payload_compare.py) is correct if its translation is within CORRECT_M of the
reference relative pose (heading from the reference only here).  Reported per (method, M): the share of queries whose best candidate is correct, ROC-AUC of
the density-invariant contrast (and of contrast restricted to agreement >= 4) as a ranking of correct vs wrong, recall at 90 % precision, and recall at the
fixed rule contrast >= 3 and agreement >= 4 with its precision.

usage: PYTHONPATH=. python experiments/phase6/payload_compare_roc.py --repo . --dir <payload dir> --caps 32 64 128
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("multisession_pgo_eval", Path(__file__).resolve().parent / "multisession_pgo_eval.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
PAIRS = [("loop1", "loop2"), ("loop2", "loop1"), ("loop1", "loop3"), ("loop3", "loop1"), ("loop2", "loop3"), ("loop3", "loop2")]
CORRECT_M = 10.0


def auc(score, y):
    o = np.argsort(score)
    r = np.empty(len(score))
    r[o] = np.arange(1, len(score) + 1)
    p, n = y.sum(), (~y).sum()
    return float((r[y].sum() - p * (p + 1) / 2) / (p * n)) if p and n else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--caps", type=int, nargs="+", required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    ref_T = m.make_ref_transform(m.cpe.pae.tcd.inv._livox_extrinsic(repo))
    S = {n: m.load_session(repo, n) for n in ("loop1", "loop2", "loop3")}
    for cap in a.caps:
        for method in ("clusters", "points"):
            con, agr, ok, rev = [], [], [], []
            for A, B in PAIRS:
                z = np.load(a.dir / f"constraints_{method}_{cap}_{A}__{B}.npz")
                for q, k, zz, c, ag in zip(z["q"], z["k"], z["z"], z["contrast"], z["agree"]):
                    g = ref_T(S[A]["ref_xy"][q], S[A]["ref_yaw"][q], S[B]["ref_xy"][k], S[B]["ref_yaw"][k])
                    ok.append(np.linalg.norm(zz[:2] - g[:2]) < CORRECT_M)
                    con.append(c)
                    agr.append(ag)
                dd = np.linalg.norm(S[A]["ref_xy"][:, None] - S[B]["ref_xy"][None], axis=-1).min(1)
                rev += list(dd <= CORRECT_M)
            con, agr, ok, rev = np.array(con), np.array(agr), np.array(ok), np.array(rev)
            order = np.argsort(-con)
            tp = np.cumsum(ok[order])
            prec = tp / np.arange(1, len(order) + 1)
            rec = tp / max(rev.sum(), 1)
            r90 = float(rec[prec >= 0.9].max()) if (prec >= 0.9).any() else 0.0
            rule = (con >= 3) & (agr >= 4)
            print(json.dumps({"method": method, "M": cap, "bytes_per_keyframe": 4 * cap + 360, "queries": int(len(ok)), "queries_with_a_revisit": int(rev.sum()),
                              "best_candidate_correct_share_of_revisits": round(float((ok & rev).sum() / rev.sum()), 3),
                              "auc_contrast": round(auc(con, ok), 3), "auc_contrast_agree>=4": round(auc(np.where(agr >= 4, con, -1e9), ok), 3),
                              "recall_at_90pct_precision": round(r90, 3), "rule_contrast>=3_agree>=4": {"accepted": int(rule.sum()), "precision": round(float(ok[rule].mean()), 3), "recall": round(float((ok & rule & rev).sum() / rev.sum()), 3)}}), flush=True)


if __name__ == "__main__":
    main()
