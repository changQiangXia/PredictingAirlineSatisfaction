#!/usr/bin/env python3
"""Hill-climbing blend of saved runs, in rank space.

Playground S5E11 consensus: for AUC competitions with homogeneous base models,
linear ensemblers (Ridge / hill climbing) beat nonlinear stacking, and blending
should happen on ranks because AUC only cares about ordering.

Reads oof/<run>_oof.csv and submissions/<run>.csv, greedily builds a weighted
rank average that maximises OOF AUC, and writes submissions/<out>.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def load_runs(runs: list[str]):
    y = None
    oof, test, ids = {}, {}, None
    for r in runs:
        oof_path = C.OOF / f"{r}_oof.csv"
        sub_path = C.SUBMISSIONS / f"{r}.csv"
        if not oof_path.exists() or not sub_path.exists():
            print(f"[skip] {r}: missing oof or submission file")
            continue
        od = pd.read_csv(oof_path)
        sd = pd.read_csv(sub_path)
        if y is None:
            truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
            y = od[[C.ID]].merge(truth, on=C.ID, how="left")[C.TARGET] \
                  .astype(str).str.lower().eq("true").astype(int).to_numpy()
            ids = sd[C.ID].to_numpy()
        assert (sd[C.ID].to_numpy() == ids).all(), f"{r} test ids are not aligned"
        oof[r] = rankdata(od[C.TARGET].to_numpy()) / len(od)
        test[r] = rankdata(sd[C.TARGET].to_numpy()) / len(sd)
    return y, oof, test, ids


def hill_climb(y, oof: dict, n_steps: int = 60, step: float = 0.05):
    names = sorted(oof, key=lambda k: -roc_auc_score(y, oof[k]))
    print("[info] single-model OOF AUC (descending):")
    for n in names:
        print(f"   {n:<26} {roc_auc_score(y, oof[n]):.6f}")

    current = oof[names[0]].copy()
    weights = {names[0]: 1.0}
    best = roc_auc_score(y, current)
    print(f"[info] start with {names[0]} -> {best:.6f}")

    for _ in range(n_steps):
        cand_best, cand_name = best, None
        for n in names:
            trial = (current * (1 - step)) + (oof[n] * step)
            s = roc_auc_score(y, trial)
            if s > cand_best + 1e-9:
                cand_best, cand_name = s, n
        if cand_name is None:
            break
        current = (current * (1 - step)) + (oof[cand_name] * step)
        for k in weights:
            weights[k] *= (1 - step)
        weights[cand_name] = weights.get(cand_name, 0.0) + step
        best = cand_best

    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    return current, weights, best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output submission name (no .csv)")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--n-steps", type=int, default=60)
    args = ap.parse_args()

    y, oof, test, ids = load_runs(args.runs)
    if not oof:
        raise SystemExit("no runs loaded")

    blend_oof, weights, auc = hill_climb(y, oof, n_steps=args.n_steps, step=args.step)
    print(f"[result] hill-climb OOF AUC = {auc:.6f}")
    print("[info] weights:", {k: round(v, 4) for k, v in sorted(weights.items(), key=lambda kv: -kv[1])})

    test_blend = sum(test[k] * w for k, w in weights.items())
    # map back to [0, 1] for a well-formed probability-looking submission
    test_blend = (rankdata(test_blend) - 0.5) / len(test_blend)

    out = C.SUBMISSIONS / f"{args.out}.csv"
    pd.DataFrame({C.ID: ids, C.TARGET: test_blend}).to_csv(out, index=False)
    print(f"[info] wrote {out}")

    log = dict(name=args.out, runs=list(oof), weights=weights, oof_auc=auc,
               single=dict((k, float(roc_auc_score(y, v))) for k, v in oof.items()))
    (C.LOGS / f"blend_{args.out}.json").write_text(json.dumps(log, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
