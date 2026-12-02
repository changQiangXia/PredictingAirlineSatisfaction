#!/usr/bin/env python3
"""RealMLP with Vladimir Demidov's published S6E10 hyper-parameters.

His notebook (yekenot/ps-s6-e10-realmlp-pytabkit) is the reference RealMLP for
this competition: OOF 0.961176. The important differences from pytabkit's
defaults are n_ens=8 (internal ensemble), batch_size 256, lr 0.053,
lr_sched 'flat_anneal', and handing fit() a DataFrame whose categorical
columns carry the pandas category dtype (so pytabkit sizes the embeddings).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C

PARAMS = {
    "verbosity": 0,
    "val_metric_name": "1-auc_ovr",
    "n_ens": 8,
    "n_epochs": 3,
    "batch_size": 256,
    "use_early_stopping": False,
    "early_stopping_additive_patience": 10,
    "early_stopping_multiplicative_patience": 1,
    "lr": 0.053,
    "wd": 0.015,
    "sq_mom": 0.988,
    "lr_sched": "flat_anneal",
    "wd_sched": "cos_log_15",
    "first_layer_lr_factor": 0.25,
    "embedding_size": 5,
    "max_one_hot_cat_size": 18,
    "hidden_sizes": [512, 256, 128],
    "act": "silu",
    "p_drop": 0.05,
    "p_drop_sched": "invsqrtp1e-3",
    "plr_hidden_1": 16,
    "plr_hidden_2": 8,
    "plr_act_name": "gelu",
    "plr_lr_factor": 0.1151,
    "plr_sigma": 2.33,
    "ls_eps": 0.01,
    "ls_eps_sched": "sqrt_cos",
    "add_front_scale": False,
    "bias_init_mode": "neg-uniform-dynamic-2",
    "tfms": ["one_hot", "median_center", "robust_scale", "smooth_clip",
             "embedding", "l2_normalize"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    from pytabkit import RealMLP_TD_Classifier

    print(f"[info] torch {torch.__version__} cuda={torch.cuda.is_available()}")

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = tr[C.FOLD].to_numpy()
    feats = [c for c in tr.columns if c not in (C.ID, C.FOLD, C.TARGET)]
    cat_cols = [c for c in feats if str(tr[c].dtype) == "category"]

    X = tr[feats].copy()
    Xte = te[feats].copy()
    # pandas category dtype is what lets pytabkit size the embeddings
    for c in cat_cols:
        cats = X[c].cat.categories
        Xte[c] = pd.Categorical(Xte[c].astype(str), categories=[str(v) for v in cats])
        X[c] = pd.Categorical(X[c].astype(str), categories=[str(v) for v in cats])
    num_cols = [c for c in feats if c not in cat_cols]
    for c in num_cols:
        X[c] = X[c].astype(np.float32)
        Xte[c] = Xte[c].astype(np.float32)
    if "arrival_delay_in_minutes" in num_cols:
        X["arrival_delay_in_minutes"] = X["arrival_delay_in_minutes"].fillna(0.0)
        Xte["arrival_delay_in_minutes"] = Xte["arrival_delay_in_minutes"].fillna(0.0)
    for c in num_cols:
        X[c] = X[c].fillna(X[c].median())
        Xte[c] = Xte[c].fillna(X[c].median())

    oof = np.zeros(len(X))
    test_pred = np.zeros(len(Xte))
    fl = sorted(np.unique(folds))
    if args.max_folds:
        fl = fl[: args.max_folds]
    t0 = time.time()
    for k in fl:
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        va_pred = np.zeros(len(va_idx))
        for s in args.seeds:
            p = dict(PARAMS, random_state=s, device=args.device)
            clf = RealMLP_TD_Classifier(**p)
            clf.fit(X.iloc[tr_idx], y[tr_idx], X.iloc[va_idx], y[va_idx])
            va_pred += clf.predict_proba(X.iloc[va_idx])[:, 1] / len(args.seeds)
            test_pred += clf.predict_proba(Xte)[:, 1] / (len(fl) * len(args.seeds))
            torch.cuda.empty_cache()
        oof[va_idx] = va_pred
        print(f"   fold {k}: {roc_auc_score(y[va_idx], va_pred):.6f}  ({time.time()-t0:.0f}s)", flush=True)

    mask = np.isin(folds, fl)
    auc = roc_auc_score(y[mask], oof[mask])
    print(f"[result] {args.name} OOF AUC = {auc:.6f}")
    pd.DataFrame({C.ID: tr[C.ID], C.TARGET: oof, C.FOLD: folds}).to_csv(
        C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({C.ID: te[C.ID], C.TARGET: test_pred}).to_csv(
        C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(
        dict(name=args.name, oof_auc=auc, seeds=args.seeds, params=PARAMS), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
