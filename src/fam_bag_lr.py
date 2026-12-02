#!/usr/bin/env python3
"""Bagged family selection + per-fold L2-logistic aggregation.

`fam_bag.py` averages the selected families with EQUAL weights.  The S6E5/S6E8
playbook (99/115-column L2 logistic stacks) suggests a low-degree linear
aggregator can add a little on top.  This script keeps the same bagged
selection discipline and, inside each blind fold, fits a logistic regression on
the *selected* families only (fitted on the other four folds, applied to the
held-out fold -> honest).  The five fold models are averaged in rank space on
the test side.

    python src/fam_bag_lr.py --out famBagLR --rounds 16
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from meta_mix import r01


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="famBagLR")
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--gate", type=float, default=0.96250)
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    def fn(v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v, dtype=float)
        for k in np.unique(folds):
            m = folds == k
            out[m] = r01(v[m])
        return out

    def loof(n: str) -> np.ndarray:
        d = pd.read_csv(C.OOF / f"{n}_oof.csv")
        return truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()

    def tst(n: str) -> np.ndarray:
        return r01(pd.read_csv(C.SUBMISSIONS / f"{n}.csv")["satisfaction"].to_numpy())

    M, T, sc = {}, {}, []
    for p in sorted(glob.glob(str(C.OOF / "poolNN*_oof.csv"))):
        n = os.path.basename(p).replace("_oof.csv", "")
        if not (C.SUBMISSIONS / f"{n}.csv").exists() or "boost" in n.lower():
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

    bags_oof, bags_test, picks = [], [], []
    for k in range(5):
        trf = [f for f in range(5) if f != k]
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
        # ---- honest L2 logistic aggregation on the selected families ----
        tr_row = np.isin(folds, trf)
        Xtr = np.column_stack([M[x][tr_row] for x in sel])
        lr = LogisticRegression(C=args.C, max_iter=2000, solver="lbfgs")
        lr.fit(Xtr, y[tr_row])
        va_row = folds == k
        oof_k = lr.predict_proba(np.column_stack([M[x][va_row] for x in sel]))[:, 1]
        tt = lr.predict_proba(np.column_stack([T[x] for x in sel]))[:, 1]
        o = np.zeros(len(y))
        o[va_row] = oof_k
        bags_oof.append(o)
        bags_test.append(r01(tt))
        picks.append(sel)
        print(f"   fold {k}: {len(sel)} families -> honest held-out AUC "
              f"{roc_auc_score(y[va_row], oof_k):.7f} (equal-weight {mean_auc(sel, [k]):.7f})",
              flush=True)

    mix = r01(np.mean(bags_oof, axis=0))
    mixt = r01(np.mean(bags_test, axis=0))
    per_fold = [float(roc_auc_score(y[folds == k], mix[folds == k])) for k in range(5)]
    auc = float(np.mean(per_fold))
    print(f"[result] {args.out}: bagged-LR OOF (mean of honest folds) {auc:.7f} | per-fold {per_fold}")
    pd.DataFrame({"id": test_ids, "satisfaction": mixt}).to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    pd.DataFrame({"id": truth["id"], "satisfaction": mix, "fold": folds}).to_csv(
        C.OOF / f"{args.out}_oof.csv", index=False)
    (C.LOGS / f"{args.out}.json").write_text(json.dumps(
        dict(name=args.out, C=args.C, bags=[list(s) for s in picks], oof=auc, per_fold=per_fold), indent=2))
    print(f"[saved] submissions/{args.out}.csv + oof/{args.out}_oof.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
