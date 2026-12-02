#!/usr/bin/env python3
"""Bagged family selection -> the robust family soup (`famBag`).

Finding (07:38 CST): bagging the *selection* removes the single-selection
overfitting of a plain greedy soup. Procedure:

  for each held-out fold k:
      run the forward-greedy family selection on the other four folds only
      -> one "blind-to-fold-k" soup (OOF for fold k + test predictions)
  average the five soups in rank space

The OOF printed per fold is therefore honest for that fold, and the test side is
the average of five fold-blind selections (a standard bagged procedure).

    python src/fam_bag.py --out famBag --rounds 16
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
    ap.add_argument("--out", default="famBag")
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--gate", type=float, default=0.96250)
    ap.add_argument("--swap", action="store_true",
                    help="after the forward greedy stops, run 1-swap local search "
                         "(replace one selected family by an unselected one while it helps)")
    ap.add_argument("--swap-passes", type=int, default=3)
    ap.add_argument("--bag-scheme", default="kfold", choices=["kfold", "l2o"],
                    help="kfold = 5 bags, each blind to one fold (current production); "
                         "l2o = 10 bags, each blind to a PAIR of folds (more bags, less data per bag)")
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

    M, T, sc = {}, {}, []
    for p in sorted(glob.glob(str(C.OOF / "poolNN*_oof.csv"))):
        n = os.path.basename(p).replace("_oof.csv", "")
        if not (C.SUBMISSIONS / f"{n}.csv").exists():
            continue
        if "boost" in n.lower():          # leaked OOF -> never in the pool (see §67)
            continue
        o = fn(loof(n))
        own = float(np.mean([roc_auc_score(y[folds == k], o[folds == k]) for k in range(5)]))
        if own >= args.gate:
            M[n], T[n] = o, tst(n)
            sc.append((own, n))
    sc.sort(reverse=True, key=lambda x: x[0])
    print(f"[info] {len(sc)} candidates pass the {args.gate} gate", flush=True)

    def mean_auc(keys, fset):
        m = r01(sum(M[k] for k in keys) / len(keys))
        return float(np.mean([roc_auc_score(y[folds == f], m[folds == f]) for f in fset]))

    if args.bag_scheme == "kfold":
        schemes = [([f for f in range(5) if f != k], [k]) for k in range(5)]
    else:
        schemes = [([f for f in range(5) if f not in (i, j)], [i, j])
                   for i in range(5) for j in range(i + 1, 5)]

    bags_oof, bags_test, picks, blind = [], [], [], {k: [] for k in range(5)}
    for trf, hold in schemes:
        sel = [sc[0][1]]
        best = mean_auc(sel, trf)
        improved = True
        while improved and len(sel) < args.rounds:
            improved, pick = False, None
            for _, nm in sc:
                if nm in sel:
                    continue
                s = mean_auc(sel + [nm], trf)
                if s > best + 1e-8:
                    best, pick = s, nm
            if pick:
                sel.append(pick)
                improved = True
        if args.swap:
            for _ in range(args.swap_passes):
                moved = False
                for i in range(len(sel)):
                    for _, cand in sc:
                        if cand in sel:
                            continue
                        trial = sel[:i] + [cand] + sel[i + 1:]
                        s = mean_auc(trial, trf)
                        if s > best + 1e-8:
                            best, sel, moved = s, trial, True
                if not moved:
                    break
        o = r01(sum(M[x] for x in sel) / len(sel))
        tt = r01(sum(T[x] for x in sel) / len(sel))
        bags_oof.append(o); bags_test.append(tt); picks.append(sel)
        for k in hold:
            blind[k].append(len(bags_oof) - 1)
        print(f"   bag {len(bags_oof)-1} (blind to {hold}): {len(sel)} families -> "
              + " / ".join(f"fold {k} {roc_auc_score(y[folds == k], o[folds == k]):.7f}" for k in hold),
              flush=True)

    print("[honest] per-fold blind-bag estimate (only bags that never saw that fold):", flush=True)
    honest = []
    for k in range(5):
        mix_k = r01(np.mean([bags_oof[i] for i in blind[k]], axis=0))
        a = float(roc_auc_score(y[folds == k], mix_k[folds == k]))
        honest.append(a)
        print(f"   fold {k}: {len(blind[k])} blind bags -> {a:.7f}", flush=True)
    print(f"[honest] mean of blind folds = {float(np.mean(honest)):.7f}", flush=True)

    mix = r01(np.mean(bags_oof, axis=0))
    mixt = r01(np.mean(bags_test, axis=0))
    print(f"[result] {args.out}: bagged OOF {np.mean([roc_auc_score(y[folds==k], mix[folds==k]) for k in range(5)]):.7f}")
    pd.DataFrame({"id": test_ids, "satisfaction": mixt}).to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    pd.DataFrame({"id": truth["id"], "satisfaction": mix, "fold": folds}).to_csv(C.OOF / f"{args.out}_oof.csv", index=False)
    (C.LOGS / f"{args.out}.json").write_text(json.dumps(
        dict(name=args.out, bags=[list(s) for s in picks]), indent=2))
    print(f"[saved] submissions/{args.out}.csv + oof/{args.out}_oof.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
