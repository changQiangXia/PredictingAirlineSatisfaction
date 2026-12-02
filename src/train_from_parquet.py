#!/usr/bin/env python3
"""Train a model on nn_features_*.parquet, emit the standard OOF + submission.

Keeps one code path for members built on the parquet feature matrix (which
adds the om_* original-target-mean family on top of v4 + orig features).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm", choices=["lgbm", "hgb"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--rounds", type=int, default=6000)
    ap.add_argument("--early-stopping", type=int, default=200)
    args = ap.parse_args()

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = tr[C.FOLD].to_numpy()
    test_ids = te[C.ID].to_numpy()

    feats = [c for c in tr.columns if c not in (C.ID, C.FOLD, C.TARGET)]
    cat_cols = [c for c in feats if str(tr[c].dtype) == "category"]
    print(f"[info] {args.name}: rows={len(tr)} features={len(feats)} categorical={len(cat_cols)}")

    oof = np.zeros(len(tr))
    test_pred = np.zeros(len(te))
    iters, t0 = [], time.time()

    for k in sorted(np.unique(folds)):
        tr_idx, va_idx = np.where(folds != k)[0], np.where(folds == k)[0]
        x_tr, x_va, x_te = tr.iloc[tr_idx][feats], tr.iloc[va_idx][feats], te[feats]

        if args.model == "lgbm":
            import lightgbm as lgb

            params = dict(objective="binary", metric="auc", learning_rate=0.02,
                          num_leaves=64, max_depth=6, min_child_samples=200,
                          feature_fraction=0.4, bagging_fraction=0.85, bagging_freq=1,
                          lambda_l2=20.0, verbose=-1, num_threads=10, seed=42)
            dtr = lgb.Dataset(x_tr, label=y[tr_idx], categorical_feature=cat_cols)
            dva = lgb.Dataset(x_va, label=y[va_idx], reference=dtr)
            b = lgb.train(params, dtr, num_boost_round=args.rounds, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(args.early_stopping, verbose=False)])
            iters.append(b.best_iteration)
            oof[va_idx] = b.predict(x_va, num_iteration=b.best_iteration)
            test_pred += b.predict(x_te, num_iteration=b.best_iteration) / 5
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier

            clf = HistGradientBoostingClassifier(
                learning_rate=0.06, max_iter=args.rounds, max_leaf_nodes=64,
                min_samples_leaf=80, l2_regularization=1.0, early_stopping=True,
                validation_fraction=0.1, n_iter_no_change=40, random_state=42)
            clf.fit(x_tr, y[tr_idx])
            iters.append(int(clf.n_iter_))
            oof[va_idx] = clf.predict_proba(x_va)[:, 1]
            test_pred += clf.predict_proba(x_te)[:, 1] / 5
        print(f"   fold {k}: auc={roc_auc_score(y[va_idx], oof[va_idx]):.6f} iters={iters[-1]}")

    auc = roc_auc_score(y, oof)
    print(f"[result] {args.name} OOF AUC = {auc:.6f}  ({time.time()-t0:.0f}s)")
    pd.DataFrame({C.ID: tr[C.ID], C.TARGET: oof, C.FOLD: folds}) \
        .to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({C.ID: test_ids, C.TARGET: test_pred}) \
        .to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(
        dict(name=args.name, model=args.model, oof_auc=auc, iters=iters), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
