#!/usr/bin/env python3
"""Recover the dropped `Inflight service` column from the original (CC0) survey
and test whether its conditional expectation adds signal to a competition model.

The original dataset the competition was generated from has 14 service ratings;
the competition keeps only 13 (all but `Inflight service`). On the original rows
the hidden column is worth +6.3e-4 AUC, so if a synthetic row's label depends on
it, its conditional expectation is genuinely new information.

    python src/latent_inflight.py            # 5-fold LGBM A/B on competition data
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import s6e10_common as C

CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]
HIDDEN = "Inflight service"


def build_hidden_expectation() -> tuple[np.ndarray, np.ndarray, float]:
    og = pd.read_csv(C.ROOT / "external" / "original" / "train.csv")
    feats = [c for c in og.columns if c not in ("Unnamed: 0", "id", "satisfaction")]
    others = [c for c in feats if c != HIDDEN]
    Xs = []
    for df in (og,):
        X = df[others].copy()
        for c in CATS:
            X[c] = pd.Categorical(df[c]).codes
        X["Arrival Delay in Minutes"] = X["Arrival Delay in Minutes"].fillna(-1)
        Xs.append(X)
    X = Xs[0]
    y = og[HIDDEN].to_numpy(np.float64)
    oof = np.zeros(len(og))
    for trn, val in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y.astype(int)):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                               verbose=-1, n_jobs=6, random_state=42)
        m.fit(X.iloc[trn], y[trn])
        oof[val] = m.predict(X.iloc[val])
    corr = float(np.corrcoef(oof, y)[0, 1])
    mae = float(np.abs(oof - y).mean())
    final = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                               verbose=-1, n_jobs=6, random_state=42).fit(X, y)
    out = []
    for name in ("train.csv", "test.csv"):
        d = pd.read_csv(C.INPUT / name)
        Xd = d[others].copy()
        for c in CATS:
            codes = dict(zip(pd.Categorical(og[c]).categories, range(len(pd.Categorical(og[c]).categories))))
            Xd[c] = Xd[c].map(codes)
        Xd["Arrival Delay in Minutes"] = Xd["Arrival Delay in Minutes"].fillna(-1)
        out.append(final.predict(Xd))
    print(f"[info] hidden-column recovery: corr={corr:.3f} MAE={mae:.3f}")
    return out[0], out[1], corr


def main() -> int:
    t0 = time.time()
    tr = pd.read_csv(C.INPUT / "train.csv")
    y = tr[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    nn = pd.read_parquet(C.ROOT / "nn_features2_train.parquet")
    auxev = [c for c in nn.columns if c.startswith("auxev_")]

    ev_tr, _, corr = build_hidden_expectation()
    base = tr[["Age", "Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"]].copy()
    for c in CATS:
        base[c] = pd.Categorical(tr[c]).codes
    base["Arrival Delay in Minutes"] = base["Arrival Delay in Minutes"].fillna(-1)
    base = pd.concat([base, nn[auxev].reset_index(drop=True)], axis=1)
    plus = base.copy()
    plus["inflight_service_ev"] = ev_tr

    def cv(X, tag):
        oof = np.zeros(len(y))
        for k in sorted(np.unique(folds)):
            trn, val = folds != k, folds == k
            m = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.03, num_leaves=63,
                                   min_child_samples=50, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.7, reg_lambda=1.0, verbose=-1,
                                   n_jobs=6, random_state=42)
            m.fit(X[trn], y[trn])
            oof[val] = m.predict_proba(X[val])[:, 1]
        auc = roc_auc_score(y, oof)
        print(f"[result] {tag:28s} OOF AUC {auc:.6f}   ({time.time()-t0:.0f}s)")
        return auc, oof

    a, _ = cv(base, "A: auxev only")
    b, oof_b = cv(plus, "B: auxev + recovered inflight")
    print(f"[summary] recovered-column gain = {b - a:+.6f} (recovery corr {corr:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
