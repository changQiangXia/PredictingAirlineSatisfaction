#!/usr/bin/env python3
"""Equal-weight rank consensus of N candidates (method-level averaging).

    python src/mixN.py --names famBag3 famBag3s famBag3g famBag3_l2o --out famSoupCons

All inputs must be honest (or at least all carry the same optimism class), since
the consensus is only a variance-reduction step over equivalent methods.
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
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    def r01(v):
        return rankdata(v) / len(v)

    def loof(n):
        d = pd.read_csv(C.OOF / f"{n}_oof.csv")
        return truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()

    def tst(n):
        s = pd.read_csv(C.SUBMISSIONS / f"{n}.csv")
        if "id" in s.columns:
            s = pd.DataFrame({"id": test_ids}).merge(s[["id", "satisfaction"]], on="id", how="left")
        return r01(s["satisfaction"].to_numpy())

    def fm(o):
        return float(np.mean([roc_auc_score(y[folds == k], o[folds == k]) for k in range(5)]))

    w = np.array(args.weights, dtype=float) if args.weights else np.ones(len(args.names))
    w = w / w.sum()
    for n, wi in zip(args.names, w):
        print(f"[info] {n}: fold-mean OOF {fm(np.nan_to_num(loof(n), nan=0.5)):.7f} (w={wi:.3f})")
    mix = r01(sum(wi * r01(np.nan_to_num(loof(n), nan=0.5)) for n, wi in zip(args.names, w)))
    final = r01(sum(wi * tst(n) for n, wi in zip(args.names, w)))
    a = fm(mix)
    print(f"[result] {args.out}: consensus OOF {a:.7f}")
    pd.DataFrame({"id": test_ids, "satisfaction": final}).to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    pd.DataFrame({"id": truth["id"], "satisfaction": mix, "fold": folds}).to_csv(
        C.OOF / f"{args.out}_oof.csv", index=False)
    (C.LOGS / f"{args.out}.json").write_text(json.dumps(
        dict(name=args.out, members=args.names, weights=list(map(float, w)), oof=a), indent=2))
    print(f"[saved] submissions/{args.out}.csv + oof/{args.out}_oof.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
