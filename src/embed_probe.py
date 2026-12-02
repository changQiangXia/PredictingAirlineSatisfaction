#!/usr/bin/env python3
"""Cheap probe: do TabPFN row embeddings add anything on top of the raw features?

Cross-fitted by construction: fold k's embeddings come from a TabPFN fitted on
the *other* folds only, so no row's own label is in its context.

Three LGBM arms on the same folds (features only / embeddings only / both) plus a
shuffled-embedding control tell us within ~20 minutes whether the direction is
worth scaling to the full cross-fitted pipeline.

    python src/embed_probe.py --ctx 100000 --val-rows 50000 --test-rows 50000
"""

from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import s6e10_common as C

CKPT = C.ROOT / "cache" / "tabpfn_ckpt" / "tabpfn-v3.5-20260909.safetensors"


def prep():
    tr = pd.read_csv(C.INPUT / "train.csv")
    te = pd.read_csv(C.INPUT / "test.csv")
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    feats = [c for c in te.columns if c != C.ID]
    cats = [c for c in ["Gender", "Customer Type", "Type of Travel", "Class"] if c in feats]
    full = pd.concat([tr[feats], te[feats]], ignore_index=True)
    for c in cats:
        full[c] = full[c].astype("category").cat.codes
    full["Arrival Delay in Minutes"] = full["Arrival Delay in Minutes"].fillna(-1)
    X = full.to_numpy(np.float32)
    cat_idx = [full.columns.get_loc(c) for c in cats]
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    return X[: len(tr)], X[len(tr):], y, folds, cat_idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=100_000)
    ap.add_argument("--val-rows", type=int, default=50_000)
    ap.add_argument("--test-rows", type=int, default=50_000)
    ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from tabpfn import TabPFNClassifier

    Xtr, Xte, y, folds, cat_idx = prep()
    rng = np.random.default_rng(args.seed)
    n_tr = len(Xtr)
    emb = np.zeros((n_tr, 1024), dtype=np.float32)
    have = np.zeros(n_tr, dtype=bool)
    t0 = time.time()
    for k in sorted(np.unique(folds)):
        a = np.where(folds != k)[0]
        b = np.where(folds == k)[0]
        if args.val_rows and len(b) > args.val_rows:
            b = rng.choice(b, args.val_rows, replace=False)
        if args.ctx and len(a) > args.ctx:
            a = rng.choice(a, args.ctx, replace=False)
        clf = TabPFNClassifier(model_path=str(CKPT), n_estimators=1, device="cuda",
                               ignore_pretraining_limits=True, fit_mode="fit_with_cache",
                               kv_cache_precision="int8", categorical_features_indices=cat_idx)
        clf.fit(Xtr[a], y[a])
        e = clf.get_embeddings(Xtr[b], data_source="test")
        emb[b] = np.asarray(e).reshape(len(b), -1)
        have[b] = True
        print(f"[fold {k}] ctx {len(a):,} -> emb {len(b):,} rows ({time.time()-t0:.0f}s)", flush=True)
        del clf

    idx = np.where(have)[0]
    print(f"[info] cross-fitted embeddings for {len(idx):,} rows", flush=True)
    del Xte

    P = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, verbose=-1,
             num_threads=16, seed=args.seed)

    def run(name, use_feat, use_emb, shuffle_emb=False):
        oof = np.full(len(idx), np.nan)
        fk = folds[idx]
        for k in sorted(np.unique(fk)):
            trm = fk != k
            vam = fk == k
            parts, vparts = [], []
            if use_feat:
                parts.append(Xtr[idx][trm])
                vparts.append(Xtr[idx][vam])
            if use_emb:
                e = emb[idx]
                if shuffle_emb:
                    e = e.copy()
                    perm = rng.permutation(len(e))
                    e = e[perm]
                pca = PCA(n_components=min(args.pca, len(idx) - 1), random_state=args.seed).fit(e[trm])
                parts.append(pca.transform(e[trm]))
                vparts.append(pca.transform(e[vam]))
            A = np.hstack(parts) if len(parts) > 1 else parts[0]
            B = np.hstack(vparts) if len(vparts) > 1 else vparts[0]
            m = lgb.train(P, lgb.Dataset(A, y[idx][trm]), args.trees)
            oof[vam] = m.predict(B)
        aucs = [roc_auc_score(y[idx][fk == k], oof[fk == k]) for k in sorted(np.unique(fk))]
        print(f"[{name:12s}] fold AUC {np.round(aucs,5).tolist()} | mean {np.mean(aucs):.6f}", flush=True)
        return float(np.mean(aucs))

    base = run("features", True, False)
    emb_only = run("embeddings", False, True)
    both = run("both", True, True)
    ctrl = run("both+shuffle", True, True, shuffle_emb=True)
    print(f"\n[result] features {base:.6f} | emb-only {emb_only:.6f} | both {both:.6f} "
          f"(Δ {both-base:+.6f}) | shuffled control {ctrl:.6f} (Δ {ctrl-base:+.6f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
