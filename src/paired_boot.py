#!/usr/bin/env python3
"""Paired stratified bootstrap of the OOF AUC difference between two candidates.

Answers "is A really better than B on the OOF, or is this fold noise?" by
resampling rows (stratified by fold) with replacement and recomputing the AUC
difference.  Also reports the same bootstrap at the *public-test size* (60k
rows) so the LB-scale uncertainty is explicit.

    python src/paired_boot.py --a famBag3 --b famBag --n 400
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--sub", type=int, default=60000, help="public-test-sized subset (0 = skip)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()

    def loof(n: str) -> np.ndarray:
        d = pd.read_csv(C.OOF / f"{n}_oof.csv")
        return truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()

    A, B = np.nan_to_num(loof(args.a), nan=0.5), np.nan_to_num(loof(args.b), nan=0.5)
    d_all = float(roc_auc_score(y, A) - roc_auc_score(y, B))
    per_fold = [float(roc_auc_score(y[folds == k], A[folds == k]) - roc_auc_score(y[folds == k], B[folds == k]))
                for k in range(5)]
    print(f"[point] {args.a} - {args.b}: pooled {d_all:+.7f} | per-fold "
          f"{[round(x, 7) for x in per_fold]} | folds positive {sum(1 for x in per_fold if x > 0)}/5")

    rng = np.random.default_rng(args.seed)
    idx_by_fold = [np.where(folds == k)[0] for k in range(5)]

    def boot(n_rows: int | None) -> np.ndarray:
        out = np.empty(args.n)
        for i in range(args.n):
            if n_rows is None:
                take = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_fold])
            else:
                take = rng.choice(len(y), size=n_rows, replace=True)
            yy = y[take]
            if yy.min() == yy.max():
                out[i] = 0.0
                continue
            out[i] = roc_auc_score(yy, A[take]) - roc_auc_score(yy, B[take])
        return out

    full = boot(None)
    lo, hi = np.percentile(full, [2.5, 97.5])
    print(f"[full-size bootstraps] mean {full.mean():+.7f}  sd {full.std():.7f}  95% CI [{lo:+.7f}, {hi:+.7f}]  "
          f"P(A>B) = {(full > 0).mean():.3f}")
    if args.sub:
        sub = boot(args.sub)
        lo2, hi2 = np.percentile(sub, [2.5, 97.5])
        print(f"[{args.sub}-row bootstraps] mean {sub.mean():+.7f}  sd {sub.std():.7f}  "
              f"95% CI [{lo2:+.7f}, {hi2:+.7f}]  P(A>B) = {(sub > 0).mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
