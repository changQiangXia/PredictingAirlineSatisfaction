#!/usr/bin/env python3
"""LightGBM tail student from a03 pseudo-labels."""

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
    ap.add_argument("--name", default="a03_tail_lgb")
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--tail", type=float, default=0.05)
    ap.add_argument("--pseudo-weight", type=float, default=0.05)
    ap.add_argument("--trees", type=int, default=600)
    args = ap.parse_args()

    import lightgbm as lgb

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
    anchor_rank = (rankdata(anchor) - 0.5) / len(anchor)
    tail_mask = (anchor_rank <= args.tail) | (anchor_rank >= 1.0 - args.tail)
    pseudo = (anchor_rank >= 0.5).astype(int)
    print(f"[info] X={X.shape} Xt={Xt.shape} pseudo={tail_mask.sum():,}", flush=True)

    t0 = time.time()
    for k in args.folds:
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        Xa = np.vstack([X[a], Xt[tail_mask]])
        ya = np.concatenate([y[a], pseudo[tail_mask]])
        wa = np.concatenate([np.ones(len(a)), np.full(tail_mask.sum(), args.pseudo_weight)])
        model = lgb.LGBMClassifier(
            n_estimators=args.trees,
            learning_rate=0.04,
            num_leaves=127,
            max_depth=-1,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.30,
            reg_lambda=5.0,
            objective="binary",
            metric="auc",
            device="gpu",
            max_bin=512,
            random_state=42 + k,
            n_jobs=8,
            verbosity=-1,
        )
        model.fit(Xa, ya, sample_weight=wa)
        pv = model.predict_proba(X[b])[:, 1]
        pt = model.predict_proba(Xt)[:, 1]
        auc = roc_auc_score(y[b], pv)
        print(f"[fold {k}] AUC {auc:.6f} elapsed={(time.time()-t0)/60:.1f} min", flush=True)
        pd.DataFrame({C.ID: tr[C.ID].to_numpy()[b], C.TARGET: pv}).to_csv(
            C.OOF / f"{args.name}_f{k}_oof.csv", index=False
        )
        np.save(C.ROOT / "preds" / f"{args.name}_f{k}_test.npy", pt)
        (C.LOGS / f"{args.name}_f{k}.json").write_text(json.dumps({
            "fold": k, "auc": float(auc), "tail": args.tail,
            "pseudo_weight": args.pseudo_weight, "trees": args.trees,
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
