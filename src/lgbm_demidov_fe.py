#!/usr/bin/env python3
"""LightGBM on Demidov's feature engineering (+ our extra families).

His FE turned out to be worth ~+0.0008 for RealMLP (0.960666 -> 0.961458 on
fold 0). This checks whether the same representation also lifts our GBDT
members, which are currently ~0.0002 behind the best public LightGBM.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder

import s6e10_common as C
from realmlp_full_fe import demidov_fe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--with-ours", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-folds", type=int, default=0)
    args = ap.parse_args()

    import lightgbm as lgb

    train_raw = pd.read_csv(C.INPUT / "train.csv")
    test_raw = pd.read_csv(C.INPUT / "test.csv")
    y = train_raw[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()

    ids_tr = train_raw[C.ID].copy()
    ids_te = test_raw[C.ID].copy()
    Xr = train_raw.drop(columns=[C.TARGET, C.ID]).copy()
    Xt = test_raw.drop(columns=[C.ID]).copy()
    Xr, Xt, combos = demidov_fe(Xr, Xt)
    Xr.insert(0, C.ID, ids_tr.to_numpy())
    Xt.insert(0, C.ID, ids_te.to_numpy())
    print(f"[info] Demidov FE -> {Xr.shape[1]} cols")

    if args.with_ours:
        tr_o = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
        te_o = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
        extra = [c for c in tr_o.columns if c not in (C.ID, C.FOLD, C.TARGET)]
        Xr = Xr.merge(tr_o[[C.ID] + extra], on=C.ID, how="left")
        Xt = Xt.merge(te_o[[C.ID] + extra], on=C.ID, how="left")
        for c in extra:
            if str(Xr[c].dtype) in ("object", "category", "string"):
                Xr[c] = Xr[c].astype(str).fillna("missing")
                Xt[c] = Xt[c].astype(str).fillna("missing")
                vals = pd.Index(sorted(set(Xr[c]) | set(Xt[c])))
                Xr[c] = pd.Categorical(Xr[c], categories=vals)
                Xt[c] = pd.Categorical(Xt[c], categories=vals)
            else:
                med = Xr[c].median()
                Xr[c] = Xr[c].fillna(med).astype(np.float32)
                Xt[c] = Xt[c].fillna(med).astype(np.float32)
        print(f"[info] + our families -> {Xr.shape[1]} cols")

    feat = [c for c in Xr.columns if c != C.ID]
    # pandas 3 stores text as the new `str` dtype, which LightGBM rejects; the
    # original text columns must become category dtype here
    for c in feat:
        if str(Xr[c].dtype) in ("object", "str", "string"):
            vals = pd.Index(sorted(set(Xr[c].astype(str)) | set(Xt[c].astype(str))))
            Xr[c] = pd.Categorical(Xr[c].astype(str), categories=vals)
            Xt[c] = pd.Categorical(Xt[c].astype(str), categories=vals)
    params = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=64,
                  max_depth=6, min_child_samples=200, feature_fraction=0.4,
                  bagging_fraction=0.85, bagging_freq=1, lambda_l2=20.0,
                  verbose=-1, num_threads=10, seed=42)

    oof = np.zeros(len(Xr))
    test_pred = np.zeros(len(Xt))
    fl = sorted(np.unique(folds))
    if args.max_folds:
        fl = fl[: args.max_folds]
    t0 = time.time()
    for k in fl:
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        Xa = Xr.iloc[tr_idx][feat].copy()
        Xb = Xr.iloc[va_idx][feat].copy()
        Xc = Xt[feat].copy()
        ya, yb = y[tr_idx], y[va_idx]
        enc = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=42)
        names = [f"_{c}TE" for c in combos]
        Xa[names] = enc.fit_transform(Xa[combos], ya)
        Xb[names] = enc.transform(Xb[combos])
        Xc[names] = enc.transform(Xc[combos])
        cat_cols = [c for c in feat if str(Xr[c].dtype) == "category"]
        dtr = lgb.Dataset(Xa, label=ya, categorical_feature=cat_cols)
        dva = lgb.Dataset(Xb, label=yb, reference=dtr)
        b = lgb.train(params, dtr, num_boost_round=6000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[va_idx] = b.predict(Xb, num_iteration=b.best_iteration)
        test_pred += b.predict(Xc, num_iteration=b.best_iteration) / len(fl)
        print(f"   fold {k}: {roc_auc_score(yb, oof[va_idx]):.6f} iters={b.best_iteration} "
              f"({time.time()-t0:.0f}s)", flush=True)

    mask = np.isin(folds, fl)
    auc = roc_auc_score(y[mask], oof[mask])
    print(f"[result] {args.name} OOF AUC = {auc:.6f}")
    pd.DataFrame({C.ID: Xr[C.ID], C.TARGET: oof, C.FOLD: folds}).to_csv(
        C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({C.ID: Xt[C.ID], C.TARGET: test_pred}).to_csv(
        C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(
        dict(name=args.name, oof_auc=auc, with_ours=args.with_ours,
             n_features=len(feat) + len(combos)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
