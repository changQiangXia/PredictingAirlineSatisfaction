#!/usr/bin/env python3
"""Greedy family selection for the equal-weight family soup.

Finding (02:20 CST): the equal-weight soup of ALL families passing the strength
gate is worse than the soup of the top-12 by own OOF -> weak families dilute.
This script searches the selection directly: start from the best single family,
then repeatedly add the family that most improves the soup's 5-fold OOF.

    python src/family_select.py --rounds 16 --out famGreedy
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from meta_mix import r01


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--gate", type=float, default=0.96250)
    ap.add_argument("--out", default="famGreedy")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    def fn(v):
        out = np.empty_like(v, dtype=float)
        for k in np.unique(folds):
            m = folds == k
            out[m] = r01(v[m])
        return out

    def loof(n):
        d = pd.read_csv(C.OOF / f"{n}_oof.csv")
        return truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()

    def tst(n):
        return r01(pd.read_csv(C.SUBMISSIONS / f"{n}.csv")["satisfaction"].to_numpy())

    cand = []
    for p in sorted(glob.glob(str(C.OOF / "poolNN*_oof.csv"))):
        n = os.path.basename(p).replace("_oof.csv", "")
        if not (C.SUBMISSIONS / f"{n}.csv").exists():
            continue
        # Boost-view families take the current soup's OOF (which carries the greedy
        # selection's optimism) as an input column, so their own OOF is inflated and
        # must never enter the soup pool -- otherwise the leak compounds.
        if "boost" in n.lower():
            continue
        o = fn(loof(n))
        own = float(np.mean([roc_auc_score(y[folds == k], o[folds == k]) for k in range(5)]))
        if own >= args.gate:
            cand.append((n, own, o))
    print(f"[info] {len(cand)} candidates after the {args.gate} gate", flush=True)

    Mo = np.column_stack([c[2] for c in cand])

    def score(sel_idx):
        m = r01(Mo[:, sel_idx].mean(1))
        return float(np.mean([roc_auc_score(y[folds == k], m[folds == k]) for k in range(5)]))

    start = int(np.argmax([c[1] for c in cand]))
    sel = [start]
    best = score(sel)
    print(f"[start] {cand[start][0]}  soup OOF {best:.7f}", flush=True)
    trace = [(cand[start][0], best)]
    for r in range(args.rounds):
        gains = []
        for i in range(len(cand)):
            if i in sel:
                continue
            s = score(sel + [i])
            gains.append((s, i))
        if not gains:
            break
        s, i = max(gains)
        if s <= best + 1e-8:
            print(f"[stop] no improvement at round {r+1}", flush=True)
            break
        sel.append(i); best = s
        trace.append((cand[i][0], s))
        print(f"[round {r+1:2d}] + {cand[i][0]:48s} -> {s:.7f}", flush=True)

    Mt = np.column_stack([tst(cand[i][0]) for i in sel])
    mix = r01(Mo[:, sel].mean(1)); mixt = r01(Mt.mean(1))
    pd.DataFrame({"id": test_ids, "satisfaction": mixt}).to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    pd.DataFrame({"id": truth["id"], "satisfaction": mix, "fold": folds}).to_csv(C.OOF / f"{args.out}_oof.csv", index=False)
    (C.LOGS / f"{args.out}.json").write_text(json.dumps(dict(selected=[cand[i][0] for i in sel],
                                                             oof=best, trace=trace), indent=2))
    print(f"[result] {args.out}: {len(sel)} families, OOF {best:.7f}")
    print(f"[saved] submissions/{args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
