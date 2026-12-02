#!/usr/bin/env python3
"""XGBoost student trained on real labels plus the full a03 rank target."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="a03_rank_student")
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--pseudo-weight", type=float, default=0.10)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.04)
    args = ap.parse_args()

    import xgboost as xgb

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    cols = [c for c in te.columns if c not in (C.ID, C.FOLD, C.TARGET)]

    def matrix(df: pd.DataFrame) -> np.ndarray:
        out = df[cols].copy()
        for c in out.columns:
            if str(out[c].dtype) == "category":
                out[c] = out[c].cat.codes
        return out.fillna(0.0).to_numpy(np.float32)

    X, Xt = matrix(tr), matrix(te)
    anchor = pd.read_csv(C.ROOT / "newpub/endgame225/a03_X_dir175.csv")[C.TARGET].to_numpy()
    teacher = (rankdata(anchor) - 0.5) / len(anchor)
    print(f"[info] X={X.shape} Xt={Xt.shape}", flush=True)

    t0 = time.time()
    for k in args.folds:
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        Xa = np.vstack([X[a], Xt])
        ya = np.concatenate([y[a].astype(np.float64), teacher])
        wa = np.concatenate([np.ones(len(a)), np.full(len(teacher), args.pseudo_weight)])
        model = xgb.XGBRegressor(
            n_estimators=args.trees,
            learning_rate=args.lr,
            max_depth=args.depth,
            min_child_weight=100,
            subsample=0.8,
            colsample_bytree=0.30,
            reg_lambda=5.0,
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            device="cuda",
            max_bin=256,
            random_state=42 + k,
            n_jobs=8,
        )
        model.fit(Xa, ya, sample_weight=wa, verbose=False)
        pv = model.predict(X[b])
        pt = model.predict(Xt)
        auc = roc_auc_score(y[b], pv)
        print(f"[fold {k}] AUC {auc:.6f} elapsed={(time.time()-t0)/60:.1f} min", flush=True)
        pd.DataFrame({C.ID: tr[C.ID].to_numpy()[b], C.TARGET: pv}).to_csv(
            C.OOF / f"{args.name}_f{k}_oof.csv", index=False
        )
        np.save(C.ROOT / "preds" / f"{args.name}_f{k}_test.npy", pt)
        (C.LOGS / f"{args.name}_f{k}.json").write_text(json.dumps({
            "fold": k, "auc": float(auc), "pseudo_weight": args.pseudo_weight,
            "trees": args.trees, "depth": args.depth, "lr": args.lr,
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
