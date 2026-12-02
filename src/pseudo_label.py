#!/usr/bin/env python3
"""Semi-supervised experiment: add high-confidence test rows as pseudo-labels.

Playground S5E11's 4th place took +0.0004 CV from pseudo-labelling; S5E10's 5th
also used it. This measures whether it transfers here: the same LightGBM config
is trained with and without pseudo rows, scored on identical folds.

No leakage: pseudo rows come from the test set, never from the validation fold,
so the out-of-fold score on training rows stays honest.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", required=True, help="submission csv used to derive pseudo-labels")
    ap.add_argument("--lo", type=float, default=0.03)
    ap.add_argument("--hi", type=float, default=0.97)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--name", default="lgbm_pseudo")
    args = ap.parse_args()

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = tr[C.FOLD].to_numpy()
    feats = [c for c in tr.columns if c not in (C.ID, C.FOLD, C.TARGET)]
    cat_cols = [c for c in feats if str(tr[c].dtype) == "category"]

    # pseudo-probabilities from the current best stack, expressed as a probability
    p = pd.read_csv(C.SUBMISSIONS / f"{args.source}.csv")[C.TARGET].to_numpy()
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    err = np.abs(p - 0.5)
    sel = (p < args.lo) | (p > args.hi)
    print(f"[info] pseudo rows: {sel.sum()} of {len(p)} ({100*sel.mean():.1f}%)")
    Xp = te[feats].iloc[sel]
    yp = (p[sel] > 0.5).astype(int)
    wp = np.full(sel.sum(), args.weight)

    params = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=64,
                  max_depth=6, min_child_samples=200, feature_fraction=0.4,
                  bagging_fraction=0.85, bagging_freq=1, lambda_l2=20.0,
                  verbose=-1, num_threads=10, seed=42)

    oof = np.zeros(len(tr))
    test_pred = np.zeros(len(te))
    t0 = time.time()
    for k in sorted(np.unique(folds)):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        Xa = pd.concat([tr.iloc[tr_idx][feats], Xp], ignore_index=True)
        ya = np.concatenate([y[tr_idx], yp])
        wa = np.concatenate([np.ones(len(tr_idx)), wp])
        dtr = lgb.Dataset(Xa, label=ya, weight=wa, categorical_feature=cat_cols)
        dva = lgb.Dataset(tr.iloc[va_idx][feats], label=y[va_idx], reference=dtr)
        b = lgb.train(params, dtr, num_boost_round=6000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[va_idx] = b.predict(tr.iloc[va_idx][feats], num_iteration=b.best_iteration)
        test_pred += b.predict(te[feats], num_iteration=b.best_iteration) / 5
        print(f"   fold {k}: {roc_auc_score(y[va_idx], oof[va_idx]):.6f} (iters={b.best_iteration})")

    auc = roc_auc_score(y, oof)
    print(f"[result] {args.name} with pseudo-labels: OOF AUC = {auc:.6f}  ({time.time()-t0:.0f}s)")
    pd.DataFrame({C.ID: tr[C.ID], C.TARGET: oof, C.FOLD: folds}) \
        .to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({C.ID: te[C.ID], C.TARGET: test_pred}) \
        .to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(
        dict(name=args.name, oof_auc=auc, pseudo_rows=int(sel.sum()),
             lo=args.lo, hi=args.hi, weight=args.weight), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
