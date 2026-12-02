#!/usr/bin/env python3
"""Build a dose ladder: <anchor> + a set of family members at a given total dose.

Given tomorrow's LB feedback, the anchor may change (e.g. after `best_top90_30`
scores 0.96192 the next mixes should anchor on it). This script rebuilds the whole
ladder in one command:

    python src/ladder.py --anchor best_top90_30 --doses 0.30 0.40 0.50 \
        --families poolNN_top90 poolNN_top100_realm_pseudo poolNN_top90_rankAUC ...

It writes submissions/<tag>_d<dose>.csv + oof/<tag>_d<dose>_oof.csv, prints the
OOF fold-mean and the delta vs the anchor, and runs the submission guard.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from meta_mix import r01


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--doses", nargs="+", type=float, default=[0.30, 0.40, 0.50])
    ap.add_argument("--weights", nargs="*", type=float, default=None,
                    help="optional per-family weights (default: equal split of each dose)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    def loof(name):
        d = pd.read_csv(C.OOF / f"{name}_oof.csv")
        return truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()

    def tst(name):
        d = pd.read_csv(C.SUBMISSIONS / f"{name}.csv")
        if "id" in d.columns:
            return r01(pd.DataFrame({"id": ids}).merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy())
        return r01(d["satisfaction"].to_numpy())

    def fn(v):
        out = np.empty_like(v, dtype=float)
        for k in np.unique(folds):
            m = folds == k
            out[m] = r01(v[m])
        return out

    A = fn(loof(args.anchor)); At = tst(args.anchor)
    F = {n: fn(loof(n)) for n in args.families}; Ft = {n: tst(n) for n in args.families}
    base = [roc_auc_score(y[folds == k], A[folds == k]) for k in range(5)]
    print(f"anchor {args.anchor}: OOF fold-mean {np.mean(base):.7f}")

    w = np.array(args.weights, dtype=float) if args.weights else np.ones(len(args.families))
    w = w / w.sum()
    made = []
    for d in args.doses:
        mix = r01((1 - d) * A + sum(wi * F[n] for wi, n in zip(w, args.families)) * d)
        mixt = r01((1 - d) * At + sum(wi * Ft[n] for wi, n in zip(w, args.families)) * d)
        per = [roc_auc_score(y[folds == k], mix[folds == k]) for k in range(5)]
        dd = np.array(per) - np.array(base)
        name = f"{args.tag}_d{int(round(d*100)):02d}"
        pd.DataFrame({"id": ids, "satisfaction": mixt}).to_csv(C.SUBMISSIONS / f"{name}.csv", index=False)
        pd.DataFrame({"id": truth["id"], "satisfaction": mix, "fold": folds}).to_csv(C.OOF / f"{name}_oof.csv", index=False)
        print(f"{name:16s} dose {d:.2f}  OOF {np.mean(per):.7f}  DvsAnchor {dd.mean():+.2e}  folds+ {int((dd>0).sum())}/5")
        made.append(name)
    for n in made:
        r = subprocess.run([sys.executable, str(C.ROOT / "src/guard_submission.py"),
                            "--submission", str(C.SUBMISSIONS / f"{n}.csv"),
                            "--sample", str(C.INPUT / "sample_submission.csv")],
                           capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith("[result]")]
        print(f"  guard {n:16s} {line[0] if line else 'NO RESULT'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
