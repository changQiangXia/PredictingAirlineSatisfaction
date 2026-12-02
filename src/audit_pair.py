#!/usr/bin/env python3
"""Two-file audit: is candidate B really better than A, at public-split resolution?

Implements the comparison Chris/Georgy suggested (discussion 749621): condition on
the two OOF vectors, bootstrap the *paired* AUC difference at the size of the
public board (~60k rows), and report the interval.  Use it to decide whether a
candidate deserves one of the two final slots instead of comparing a single
shown-and-rounded public score.

    python src/audit_pair.py --a mix_s31_25 --b tpfn_super --budget 0.0001

Both names must have ``oof/<name>_oof.csv`` (id + score, any extra columns ignored).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def load(name: str, truth: pd.DataFrame) -> np.ndarray:
    d = pd.read_csv(C.OOF / f"{name}_oof.csv")
    col = [c for c in d.columns if c not in ("id", "fold")][0]
    return d.set_index("id")[col].reindex(truth["id"]).to_numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--budget", type=float, default=1e-4, help="acceptable OOF AUC loss for B (B - A boundary)")
    ap.add_argument("--public-rows", type=int, default=60_000)
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", C.TARGET])
    y = truth[C.TARGET].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    a, b = load(args.a, truth), load(args.b, truth)

    def fold_mean(v):
        return float(np.mean([roc_auc_score(y[folds == k], v[folds == k]) for k in np.unique(folds)]))

    full_a, full_b = fold_mean(a), fold_mean(b)
    print(f"[oof] {args.a}: {full_a:.6f} | {args.b}: {full_b:.6f} | B-A {full_b - full_a:+.6f}")

    rng = np.random.default_rng(args.seed)
    n = len(y)
    diffs = np.empty(args.reps)
    for r in range(args.reps):
        idx = rng.choice(n, args.public_rows, replace=False)
        diffs[r] = roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"[boot] public-sized paired diff: mean {diffs.mean():+.6f} | 95% [{lo:+.6f}, {hi:+.6f}]")
    print(f"[rule] budget {args.budget:+.6f}: " + (
        "B dominates (whole interval above boundary) -> keep as slot-2 hypothesis" if lo > -args.budget else
        "B is dominated (whole interval below boundary) -> drop" if hi < -args.budget else
        "unresolved at this boundary -> treat as equivalent, decide by composition/hedge value"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
