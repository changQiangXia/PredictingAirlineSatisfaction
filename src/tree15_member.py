#!/usr/bin/env python3
"""15-fold GPU tree members (LGBM / XGBoost / CatBoost) on our curated matrix.

    python src/tree15_member.py --algo xgb --name xgb15_core
    python src/tree15_member.py --algo cat --name cat15_core
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="xgb", choices=["xgb", "cat"])
    ap.add_argument("--name", default=None)
    ap.add_argument("--folds", type=int, default=15)
    args = ap.parse_args()
    name = args.name or f"{args.algo}{args.folds}_core"
    fold_file = f"train_folds{args.folds}.csv"

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    cols = [c for c in tr.columns if c not in ("id", "fold", "satisfaction")]
    y = tr["satisfaction"].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    def mat(d):
        o = d[cols].copy()
        for c in o.columns:
            if str(o[c].dtype) == "category":
                o[c] = o[c].cat.codes
        return o.to_numpy(np.float32)

    X, Xt = mat(tr), mat(te)
    oof = np.zeros(len(y))
    test = np.zeros(len(Xt))
    t0 = time.time()
    for k in sorted(np.unique(folds)):
        a, b = folds != k, folds == k
        if args.algo == "xgb":
            from xgboost import XGBClassifier
            m = XGBClassifier(n_estimators=800, learning_rate=0.03, max_depth=7, subsample=0.8,
                              colsample_bytree=0.7, reg_lambda=5.0, tree_method="hist", device="cuda",
                              eval_metric="auc", n_jobs=8)
        else:
            from catboost import CatBoostClassifier
            m = CatBoostClassifier(iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=3.0,
                                   task_type="GPU", verbose=0, allow_writing_files=False, thread_count=8)
        m.fit(X[a], y[a])
        oof[b] = m.predict_proba(X[b])[:, 1]
        test += m.predict_proba(Xt)[:, 1] / len(np.unique(folds))
        print(f"[fold {k}] AUC {roc_auc_score(y[b], oof[b]):.6f} ({time.time()-t0:.0f}s)", flush=True)

    fm = float(np.mean([roc_auc_score(y[folds == k], oof[folds == k]) for k in np.unique(folds)]))
    print(f"[result] {name}: mean OOF {fm:.6f} | pooled {roc_auc_score(y, oof):.6f}")
    pd.DataFrame({"id": tr["id"], C.TARGET: oof, C.FOLD: folds}).to_csv(C.OOF / f"{name}_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, C.TARGET: rankdata(test) / len(test)}).to_csv(C.SUBMISSIONS / f"{name}.csv", index=False)
    np.save(C.ROOT / "shared" / f"oof_{name}.npy", oof)
    np.save(C.ROOT / "shared" / f"test_{name}.npy", test)
    print(f"[write] oof/{name}_oof.csv + submissions/{name}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
