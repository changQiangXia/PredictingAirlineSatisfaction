#!/usr/bin/env python3
"""Fold-consistent pseudo-labels.

The naive version (pseudo-labels from our own 5-fold stack) leaks: 80% of every
10-fold validation fold sits inside those stack members' training rows, so the
labels carry information about the validation targets.

Here, for each outer fold k, the pseudo-source model is trained ONLY on the
rows with fold != k, then predicts the test set. Training an outer model on
those pseudo rows is then honest, because no validation target influenced the
labels.

Writes external/pseudo_fold{k}.csv with the selected test rows and their labels.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-file", default="train_folds10.csv")
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--out-prefix", default="pseudo_fold")
    args = ap.parse_args()

    import lightgbm as lgb

    train_raw, test_raw = C.load_raw()
    y = train_raw[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    tr_f, te_f, feats = C.build_features(train_raw, test_raw, "v4")
    cat_cols = [c for c in feats if str(tr_f[c].dtype) == "category"]
    params = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=64,
                  max_depth=6, min_child_samples=200, feature_fraction=0.5,
                  bagging_fraction=0.85, bagging_freq=1, lambda_l2=10.0,
                  verbose=-1, num_threads=10, seed=42)
    t0 = time.time()
    meta = {}
    for k in sorted(np.unique(folds)):
        tr_idx = np.where(folds != k)[0]
        d = lgb.Dataset(tr_f.iloc[tr_idx][feats], label=y[tr_idx], categorical_feature=cat_cols)
        b = lgb.train(params, d, num_boost_round=1200)
        p = b.predict(te_f[feats])
        r = rankdata(p)
        n = len(p)
        lo = r <= n * args.frac
        hi = r > n * (1 - args.frac)
        sel = lo | hi
        out = pd.DataFrame({C.ID: te_f[C.ID].to_numpy()[sel],
                            C.TARGET: hi[sel].astype(int),
                            "_score": p[sel]})
        path = C.ROOT / "external" / f"{args.out_prefix}{k}.csv"
        out.to_csv(path, index=False)
        meta[k] = dict(rows=int(sel.sum()), auc_source=None)
        print(f"  fold {k}: wrote {path.name} rows={sel.sum()} ({time.time()-t0:.0f}s)", flush=True)
    (C.ROOT / "external" / f"{args.out_prefix}_meta.json").write_text(json.dumps(meta, indent=2))
    print("[done] fold-safe pseudo labels written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
