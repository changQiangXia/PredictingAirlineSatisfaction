#!/usr/bin/env python3
"""Adversarial validation (train vs test) on GPU + per-feature drift effect sizes.

Large sample sizes make the adversarial AUC drift upward even for negligible
differences, so the decision uses both the AUC and the effect size of every
feature (standardised mean difference and KS distance).

    python src/adversarial.py --features parquet   # 115 engineered columns
    python src/adversarial.py --features raw       # 21 raw columns
"""

from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import s6e10_common as C


def load(features: str):
    if features == "parquet":
        tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
        te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
        cols = [c for c in tr.columns if c not in ("id", "fold", "satisfaction")]
        def num(d):
            out = d[cols].copy()
            for c in out.columns:
                if str(out[c].dtype) == "category":
                    out[c] = out[c].cat.codes
            return out.to_numpy(np.float32)
        return num(tr), num(te), cols
    tr = pd.read_csv(C.INPUT / "train.csv")
    te = pd.read_csv(C.INPUT / "test.csv")
    cols = [c for c in te.columns if c != "id"]
    full = pd.concat([tr[cols], te[cols]], ignore_index=True)
    for c in ["Gender", "Customer Type", "Type of Travel", "Class"]:
        full[c] = full[c].astype("category").cat.codes
    full["Arrival Delay in Minutes"] = full["Arrival Delay in Minutes"].fillna(-1)
    X = full.to_numpy(np.float32)
    return X[: len(tr)], X[len(tr):], cols


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="parquet", choices=["parquet", "raw"])
    ap.add_argument("--trees", type=int, default=300)
    args = ap.parse_args()

    Xtr, Xte, cols = load(args.features)
    X = np.vstack([Xtr, Xte])
    dom = np.r_[np.zeros(len(Xtr), int), np.ones(len(Xte), int)]
    print(f"[info] {args.features}: {Xtr.shape[0]:,} train + {Xte.shape[0]:,} test, {X.shape[1]} features", flush=True)

    P = dict(objective="binary", device_type="cuda", gpu_use_dp=False, learning_rate=0.05,
             num_leaves=63, min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.8,
             bagging_freq=1, verbose=-1, num_threads=8, seed=0)
    oof = np.zeros(len(X))
    imps = np.zeros(len(cols))
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, dom)):
        m = lgb.train(P, lgb.Dataset(X[a], dom[a]), args.trees)
        oof[b] = m.predict(X[b])
        imps += m.feature_importance("gain")
        print(f"[fold {k}] domain AUC {roc_auc_score(dom[b], oof[b]):.5f}", flush=True)
    print(f"[result] adversarial AUC (pooled) {roc_auc_score(dom, oof):.5f}")

    rows = []
    for j, c in enumerate(cols):
        a, b = Xtr[:, j], Xte[:, j]
        sd = np.sqrt((a.var() + b.var()) / 2) or 1.0
        smd = abs(a.mean() - b.mean()) / sd
        ks = ks_2samp(a, b).statistic
        rows.append((smd, ks, imps[j], c))
    tab = pd.DataFrame(rows, columns=["smd", "ks", "gain", "feature"]).sort_values("smd", ascending=False)
    print("\n[top drift by standardised mean difference]")
    print(tab.head(15).to_string(index=False, formatters={"smd": "{:.4f}".format, "ks": "{:.4f}".format, "gain": "{:.0f}".format}))
    tab.to_csv(C.LOGS / f"adversarial_{args.features}.csv", index=False)
    print(f"\n[write] logs/adversarial_{args.features}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
