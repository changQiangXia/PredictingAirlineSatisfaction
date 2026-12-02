#!/usr/bin/env python3
"""Two-component rank blend (weights on the OOF/test rank scale).

    python src/mix2.py --a famBag --wa 0.50 --b d25_poolNN25 --out mix_soup50

Writes submissions/<out>.csv + oof/<out>_oof.csv and prints the fold-mean OOF
of both endpoints and the mix (so the transfer expectation is explicit).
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
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--wa", type=float, default=0.5, help="weight of --a in the rank blend")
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

    def foldmean(o):
        return float(np.mean([roc_auc_score(y[folds == k], o[folds == k]) for k in range(5)]))

    A, B = np.nan_to_num(loof(args.a), nan=0.5), np.nan_to_num(loof(args.b), nan=0.5)
    Ar, Bt = tst(args.a), tst(args.b)
    mix = (1 - args.wa) * r01(B) + args.wa * r01(A)
    final = r01((1 - args.wa) * Bt + args.wa * Ar)
    print(f"[info] {args.a}: {foldmean(A):.7f} | {args.b}: {foldmean(B):.7f}")
    print(f"[result] {args.out}: wa={args.wa} -> OOF {foldmean(mix):.7f} "
          f"(per-fold {[round(float(roc_auc_score(y[folds==k], mix[folds==k])), 7) for k in range(5)]})")
    pd.DataFrame({"id": test_ids, "satisfaction": final}).to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    pd.DataFrame({"id": truth["id"], "satisfaction": mix, "fold": folds}).to_csv(
        C.OOF / f"{args.out}_oof.csv", index=False)
    (C.LOGS / f"{args.out}.json").write_text(json.dumps(
        dict(name=args.out, a=args.a, b=args.b, wa=args.wa, oof=foldmean(mix)), indent=2))
    print(f"[saved] submissions/{args.out}.csv + oof/{args.out}_oof.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
