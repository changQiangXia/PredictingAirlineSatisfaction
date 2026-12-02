#!/usr/bin/env python3
"""Greedy (Caruana) weight search over a small set of already-fitted candidates,
scored by OOF AUC, then applied to the test side.

Only OOF is used for the weights (never the leaderboard). Each component is
rank-transformed first, so the blend is scale-free -- appropriate for AUC.

    python src/blend_hillclimb.py --out blend_hc --components loose:submissions/mega_clean331_c003.csv:oof/clean292_member_member_oof.csv ...
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--components", nargs="+", required=True,
                    help="name:test_csv:oof_csv (test first, then OOF)")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--save-json", default=None)
    args = ap.parse_args()

    y = pd.read_csv(C.INPUT / "train.csv", usecols=[C.TARGET])[C.TARGET] \
        .astype(str).str.lower().eq("true").astype(int).to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    names, O, T = [], [], []
    for spec in args.components:
        name, tp, op = spec.split(":")
        o = pd.read_csv(C.ROOT / op)[C.TARGET].to_numpy()
        t = pd.read_csv(C.ROOT / tp)[C.TARGET].to_numpy()
        assert len(o) == len(y) and len(t) == len(test_ids), name
        names.append(name)
        O.append(rankdata(o) / len(o))
        T.append(rankdata(t) / len(t))
        print(f"[info] {name:12s} OOF AUC {roc_auc_score(y, O[-1]):.7f}")

    counts = np.zeros(len(names))
    cur = np.zeros(len(y))
    best = 0.0
    for step in range(args.steps):
        scores = []
        n = counts.sum()
        for i in range(len(names)):
            cand = (cur * n + O[i]) / (n + 1)
            scores.append(roc_auc_score(y, cand))
        j = int(np.argmax(scores))
        if scores[j] <= best + 1e-9 and n > 0:
            break
        best = scores[j]
        cur = (cur * n + O[j]) / (n + 1)
        counts[j] += 1
        print(f"  step {step+1:2d}: +{names[j]:12s} OOF {best:.7f}")

    w = counts / counts.sum()
    oof_blend = sum(wi * Oi for wi, Oi in zip(w, O))
    test_blend = sum(wi * Ti for wi, Ti in zip(w, T))
    auc = roc_auc_score(y, oof_blend)
    print("[result] weights:")
    for n_, wi in sorted(zip(names, w), key=lambda x: -x[1]):
        if wi > 0:
            print(f"   {n_:12s} {wi:.3f}")
    print(f"[result] blend OOF AUC = {auc:.7f}")
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(test_blend) / len(test_blend)}) \
        .to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    if args.save_json:
        (C.LOGS / args.save_json).write_text(json.dumps(
            dict(components=names, weights=w.tolist(), oof_auc=auc), indent=2))
    print(f"[info] wrote submissions/{args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
