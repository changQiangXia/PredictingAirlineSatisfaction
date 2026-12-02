#!/usr/bin/env python3
"""Auxiliary-task features: how well does each row fit the column joint?

Idea from goodpjw0800's "Part 4" features (his meta-analysis credits the family
with +0.000062 in his stack). For each of the 13 ordinal rating columns we train
a model that predicts that column from the others, then score every row with

  aux_p_<col>   probability the model assigns to the row's ACTUAL value
  aux_ev_<col>  expected value under the model
  aux_sum_logp  sum of log probabilities = overall consistency of the row

Rows that sit off the learned manifold (generator artefacts, noise) get low
likelihood — information no per-column feature carries.

Fold-safe: the predictors for fold k are trained on rows != k, so a training
row's score never comes from a model that saw it. Test rows use the mean over
the five fold models.

Outputs external/aux_features_train.csv, external/aux_features_test.csv.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=250)
    ap.add_argument("--targets", nargs="*", default=C.RATINGS)
    args = ap.parse_args()

    import lightgbm as lgb

    train_raw, test_raw = C.load_raw()
    fold_col = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.ID, C.FOLD])
    train_raw = train_raw.merge(fold_col, on=C.ID, how="left")
    train_f, test_f, feats = C.build_features(train_raw, test_raw, "v4")
    y = train_f[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = train_f[C.FOLD].to_numpy()
    cat_cols = [c for c in feats if str(train_f[c].dtype) == "category"]

    X_all = train_f[feats]
    X_te = test_f[feats]
    n_tr, n_te = len(X_all), len(X_te)
    aux_tr = pd.DataFrame(index=np.arange(n_tr))
    aux_te = pd.DataFrame(index=np.arange(n_te))
    t0 = time.time()

    for col in args.targets:
        cls = train_f[col].astype(int).to_numpy()
        classes = np.unique(cls)
        remap = {v: i for i, v in enumerate(classes)}
        yc = np.array([remap[v] for v in cls])
        use = [c for c in feats if c != col]
        P_tr = np.zeros((n_tr, len(classes)), dtype=np.float32)
        P_te = np.zeros((n_te, len(classes)), dtype=np.float32)
        params = dict(objective="multiclass", num_class=len(classes), metric="multi_logloss",
                      learning_rate=0.08, num_leaves=31, min_child_samples=100,
                      feature_fraction=0.7, bagging_fraction=0.85, bagging_freq=1,
                      verbose=-1, num_threads=10, seed=42)
        for k in sorted(np.unique(folds)):
            tr = np.where(folds != k)[0]
            va = np.where(folds == k)[0]
            d = lgb.Dataset(X_all.iloc[tr][use], label=yc[tr], categorical_feature=[c for c in cat_cols if c != col])
            b = lgb.train(params, d, num_boost_round=args.rounds)
            P_tr[va] = b.predict(X_all.iloc[va][use])
            P_te += b.predict(X_te[use]) / len(np.unique(folds))
        aux_tr[f"aux_p_{col}"] = P_tr[np.arange(n_tr), yc]
        aux_te[f"aux_p_{col}"] = P_te[np.arange(n_te), np.searchsorted(classes, test_f[col].astype(int))].astype(np.float32)
        aux_tr[f"aux_ev_{col}"] = (P_tr @ classes.astype(np.float32))
        aux_te[f"aux_ev_{col}"] = (P_te @ classes.astype(np.float32))
        print(f"  {col:<38} mean p={aux_tr[f'aux_p_{col}'].mean():.3f}  ({time.time()-t0:.0f}s)", flush=True)

    pcols = [c for c in aux_tr if c.startswith("aux_p_")]
    aux_tr["aux_sum_logp"] = np.log(np.clip(aux_tr[pcols].to_numpy(), 1e-6, 1)).sum(1)
    aux_te["aux_sum_logp"] = np.log(np.clip(aux_te[pcols].to_numpy(), 1e-6, 1)).sum(1)

    out_tr = pd.concat([train_f[[C.ID]].reset_index(drop=True), aux_tr.reset_index(drop=True)], axis=1)
    out_te = pd.concat([test_f[[C.ID]].reset_index(drop=True), aux_te.reset_index(drop=True)], axis=1)
    out_tr.to_csv(C.ROOT / "external" / "aux_features_train.csv", index=False)
    out_te.to_csv(C.ROOT / "external" / "aux_features_test.csv", index=False)
    print(f"[done] {aux_tr.shape[1]} aux features -> external/aux_features_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
