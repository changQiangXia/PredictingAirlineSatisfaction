#!/usr/bin/env python3
"""RealMLP probe trained on real labels plus a03 tail pseudo-labels."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


PARAMS = {
    "verbosity": 0,
    "val_metric_name": "1-auc_ovr",
    "n_ens": 2,
    "n_epochs": 3,
    "batch_size": 256,
    "use_early_stopping": False,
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
    ap.add_argument("--name", default="a03_tail_realmlp")
    ap.add_argument("--folds", nargs="*", type=int, default=[0])
    ap.add_argument("--tail", type=float, default=0.05)
    args = ap.parse_args()

    import torch
    from pytabkit import RealMLP_TD_Classifier

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    feats = [c for c in te.columns if c not in (C.ID, C.FOLD, C.TARGET)]
    cat_cols = [c for c in feats if str(tr[c].dtype) == "category"]
    X, Xt = tr[feats].copy(), te[feats].copy()
    for c in cat_cols:
        cats = [str(v) for v in X[c].cat.categories]
        X[c] = pd.Categorical(X[c].astype(str), categories=cats)
        Xt[c] = pd.Categorical(Xt[c].astype(str), categories=cats)
    num_cols = [c for c in feats if c not in cat_cols]
    for c in num_cols:
        X[c] = X[c].astype(np.float32).fillna(X[c].median())
        Xt[c] = Xt[c].astype(np.float32).fillna(X[c].median())

    anchor = pd.read_csv(C.ROOT / "newpub/endgame225/a03_X_dir175.csv")[C.TARGET].to_numpy()
    anchor_rank = (rankdata(anchor) - 0.5) / len(anchor)
    tail_mask = (anchor_rank <= args.tail) | (anchor_rank >= 1.0 - args.tail)
    pseudo = (anchor_rank >= 0.5).astype(int)
    print(f"[info] X={X.shape} Xt={Xt.shape} pseudo={tail_mask.sum():,}", flush=True)

    t0 = time.time()
    for k in args.folds:
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        Xa = pd.concat([X.iloc[a], Xt.loc[tail_mask]], ignore_index=True)
        ya = np.concatenate([y[a], pseudo[tail_mask]])
        p = dict(PARAMS, random_state=42 + k, device="cuda")
        model = RealMLP_TD_Classifier(**p)
        model.fit(Xa, ya, X.iloc[b], y[b])
        pv = model.predict_proba(X.iloc[b])[:, 1]
        pt = model.predict_proba(Xt)[:, 1]
        auc = roc_auc_score(y[b], pv)
        print(f"[fold {k}] AUC {auc:.6f} elapsed={(time.time()-t0)/60:.1f} min", flush=True)
        pd.DataFrame({C.ID: tr[C.ID].to_numpy()[b], C.TARGET: pv}).to_csv(
            C.OOF / f"{args.name}_f{k}_oof.csv", index=False
        )
        np.save(C.ROOT / "preds" / f"{args.name}_f{k}_test.npy", pt)
        (C.LOGS / f"{args.name}_f{k}.json").write_text(json.dumps({
            "fold": k, "auc": float(auc), "tail": args.tail, "params": PARAMS,
        }, indent=2, default=str))
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
