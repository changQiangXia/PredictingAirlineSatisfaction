#!/usr/bin/env python3
"""Fold-safe pseudo-labels from a per-fold RealMLP (stronger source).

The first round used a per-fold LightGBM (OOF ~0.9609) as the pseudo-source.
Our strongest model family is the RealMLP on Demidov's features (~0.9612), so
using it as the source should yield better labels — still fold-safe, because
for outer fold k the source is trained only on rows with fold != k.

Writes external/psr_fold{k}.csv (test ids + labels + score).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import s6e10_common as C
from realmlp_full_fe import demidov_fe, PARAMS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-file", default="train_folds10.csv")
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--prefix", default="psr_fold")
    args = ap.parse_args()

    from pytabkit import RealMLP_TD_Classifier

    train_raw = pd.read_csv(C.INPUT / "train.csv")
    test_raw = pd.read_csv(C.INPUT / "test.csv")
    y = train_raw[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    ids_tr = train_raw[C.ID].copy(); ids_te = test_raw[C.ID].copy()
    Xr = train_raw.drop(columns=[C.TARGET, C.ID]).copy()
    Xt = test_raw.drop(columns=[C.ID]).copy()
    Xr, Xt, combos = demidov_fe(Xr, Xt)
    Xr.insert(0, C.ID, ids_tr.to_numpy()); Xt.insert(0, C.ID, ids_te.to_numpy())
    feat = [c for c in Xr.columns if c != C.ID]

    t0 = time.time()
    for k in sorted(np.unique(folds)):
        tr_idx = np.where(folds != k)[0]
        d = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
        # drop the 5-fold neighbours of this 10-fold validation block from the
        # source's training rows? Not needed: the source only sees fold != k,
        # which is exactly the outer-training set.
        Xa = Xr.iloc[tr_idx][feat]
        m = RealMLP_TD_Classifier(**dict(PARAMS, random_state=42, n_epochs=args.epochs,
                                         device="cuda"))
        m.fit(Xa, y[tr_idx])
        p = m.predict_proba(Xt[feat])[:, 1]
        r = rankdata(p); n = len(p)
        lo = r <= n * args.frac
        hi = r > n * (1 - args.frac)
        sel = lo | hi
        out = pd.DataFrame({C.ID: Xt[C.ID].to_numpy()[sel],
                            C.TARGET: hi[sel].astype(int), "_score": p[sel]})
        path = C.ROOT / "external" / f"{args.prefix}{k}.csv"
        out.to_csv(path, index=False)
        print(f"  fold {k}: rows={int(sel.sum())} ({time.time()-t0:.0f}s)", flush=True)
        import torch; torch.cuda.empty_cache()
    print("[done] fold-safe RealMLP pseudo labels written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
