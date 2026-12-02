#!/usr/bin/env python3
"""A/B: binary logloss vs pairwise-ranking objective, same data/folds/params.

The competition metric is AUC, so a pairwise (ranking) objective may align better
than logloss. Rows are grouped in random blocks of `--group` so LightGBM's
``rank:pairwise`` sees random within-group pairs, approximating global AUC.

    python src/rank_ab.py --rows 250000 --trees 300
"""

from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=250_000)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--group", type=int, default=100)
    args = ap.parse_args()

    tr = pd.read_csv(C.INPUT / "train.csv")
    te = pd.read_csv(C.INPUT / "test.csv")
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    feats = [c for c in te.columns if c != C.ID]
    full = pd.concat([tr[feats], te[feats]], ignore_index=True)
    for c in ["Gender", "Customer Type", "Type of Travel", "Class"]:
        full[c] = full[c].astype("category").cat.codes
    full["Arrival Delay in Minutes"] = full["Arrival Delay in Minutes"].fillna(-1)
    X = full.to_numpy(np.float32)[: len(tr)]

    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), min(args.rows, len(y)), replace=False)
    fk, yy = folds[idx], y[idx]
    base = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7,
                bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=8, seed=0)

    def run(name, objective):
        P = dict(base, objective=objective)
        if objective == "lambdarank":
            P["label_gain"] = [0, 1]
            P["lambdarank_truncation_level"] = args.group
        oof = np.full(len(idx), np.nan)
        for k in np.unique(fk):
            a, b = fk != k, fk == k
            if objective == "lambdarank":
                # shuffle rows, then treat consecutive blocks as ranking groups
                perm = rng.permutation(int(a.sum()))
                Xa, ya = X[idx][a][perm], yy[a][perm]
                sizes = [min(args.group, len(ya) - i) for i in range(0, len(ya), args.group)]
                ds = lgb.Dataset(Xa, ya, group=sizes)
            else:
                ds = lgb.Dataset(X[idx][a], yy[a])
            m = lgb.train(P, ds, args.trees)
            oof[b] = m.predict(X[idx][b])
        aucs = [roc_auc_score(yy[fk == k], oof[fk == k]) for k in np.unique(fk)]
        print(f"[{name:14s}] {np.round(aucs,5).tolist()} mean {np.mean(aucs):.6f}", flush=True)
        return float(np.mean(aucs))

    a = run("binary", "binary")
    b = run("lambdarank", "lambdarank")
    print(f"[result] pairwise/lambdarank - binary = {b - a:+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
