#!/usr/bin/env python3
"""15-fold GPU LightGBM on our curated 115-column matrix (our own strong member).

More training rows per fold (93.3% vs 80%) plus GPU training; inspired by the
public 15-fold stacks but built on our own feature matrix and fold file.

    python src/lgbm15_member.py --name lgbm15_core --trees 800
"""

from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lgbm15_core")
    ap.add_argument("--trees", type=int, default=800)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--fold-file", default="train_folds15.csv")
    args = ap.parse_args()

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    cols = [c for c in tr.columns if c not in ("id", "fold", "satisfaction")]
    y = tr["satisfaction"].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    def mat(d):
        o = d[cols].copy()
        for c in o.columns:
            if str(o[c].dtype) == "category":
                o[c] = o[c].cat.codes
        return o.to_numpy(np.float32)

    X, Xt = mat(tr), mat(te)
    P = dict(objective="binary", device_type="cuda", gpu_use_dp=False, learning_rate=args.lr,
             num_leaves=args.leaves, min_data_in_leaf=150, feature_fraction=0.7,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1,
             num_threads=8, seed=0)
    oof = np.zeros(len(y))
    test = np.zeros(len(Xt))
    t0 = time.time()
    for k in sorted(np.unique(folds)):
        a, b = folds != k, folds == k
        m = lgb.train(P, lgb.Dataset(X[a], y[a]), args.trees)
        oof[b] = m.predict(X[b])
        test += m.predict(Xt) / len(np.unique(folds))
        print(f"[fold {k}] AUC {roc_auc_score(y[b], oof[b]):.6f} ({time.time()-t0:.0f}s)", flush=True)
    fm = float(np.mean([roc_auc_score(y[folds == k], oof[folds == k]) for k in np.unique(folds)]))
    print(f"[result] {args.name}: 15-fold mean OOF {fm:.6f} | pooled {roc_auc_score(y, oof):.6f}")
    pd.DataFrame({"id": tr["id"], C.TARGET: oof, C.FOLD: folds}).to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, C.TARGET: rankdata(test) / len(test)}).to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    np.save(C.ROOT / "shared" / f"oof_{args.name}.npy", oof)
    np.save(C.ROOT / "shared" / f"test_{args.name}.npy", test)
    print(f"[write] oof/{args.name}_oof.csv + submissions/{args.name}.csv + shared/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
