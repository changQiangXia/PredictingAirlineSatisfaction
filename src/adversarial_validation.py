#!/usr/bin/env python3
"""Train-vs-test adversarial validation (S6E9 style drift audit).

AUC ~0.5 means train and test come from the same distribution, which supports
trusting the CV/LB relationship. Any clear deviation flags a shift that would
make OOF-based decisions unreliable in the usual way.
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="v4")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--name", default="adv_validation_v4")
    args = ap.parse_args()

    train_raw, test_raw = C.load_raw()
    train_f, test_f, feature_cols = C.build_features(train_raw, test_raw, args.features)
    X = pd.concat([train_f[feature_cols], test_f[feature_cols]], ignore_index=True)
    y = np.concatenate([np.zeros(len(train_f)), np.ones(len(test_f))]).astype(int)
    cat_cols = [c for c in feature_cols if str(X[c].dtype) == "category"]
    print(f"[info] rows={len(X)} train={len(train_f)} test={len(test_f)} cols={len(feature_cols)}")

    # LightGBM wants a single categorical dtype code space; concat already aligned
    params = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=64,
                  min_child_samples=200, feature_fraction=0.7, bagging_fraction=0.85,
                  bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=args.threads, seed=42)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof = np.zeros(len(X))
    importances = np.zeros(len(feature_cols))
    t0 = time.time()
    for k, (tr, va) in enumerate(skf.split(X, y)):
        dtr = lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=cat_cols)
        dva = lgb.Dataset(X.iloc[va], y[va], categorical_feature=cat_cols)
        m = lgb.train(params, dtr, num_boost_round=args.rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
        importances += m.feature_importance("gain")
        print(f"[fold {k}] auc={roc_auc_score(y[va], oof[va]):.6f} best_iter={m.best_iteration}"
              f" {time.time()-t0:.0f}s", flush=True)
    auc = roc_auc_score(y, oof)
    print(f"[result] adversarial AUC = {auc:.6f} (0.5 = no drift)")
    order = np.argsort(-importances)[:15]
    top = [(feature_cols[i], float(importances[i])) for i in order]
    for name, imp in top:
        print(f"   {imp:12.0f}  {name}")
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(
        dict(name=args.name, adversarial_auc=auc, features=args.features, folds=args.folds,
             top_features=[{"feature": n, "gain": g} for n, g in top]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
