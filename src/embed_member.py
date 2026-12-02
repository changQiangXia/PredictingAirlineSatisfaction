#!/usr/bin/env python3
"""Strong member = our engineered features + cross-fitted TabPFN row embeddings, LGBM.

The probe (bench: raw features 0.958641, embeddings-only 0.960054, both 0.960345,
shuffled control 0.957377) showed +1.7e-3 from the embeddings with no leakage.
This script turns that into a real pool member: raw + aux_ev + original-data
teacher features + 96 PCA dims of the TabPFN embedding, 5-fold LGBM.

    python src/embed_member.py --name emb_lgbm_v1 --pca 96 --trees 800
"""

from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import s6e10_common as C

CKPT = C.ROOT / "cache" / "tabpfn_ckpt" / "tabpfn-v3.5-20260909.safetensors"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pca", type=int, default=96)
    ap.add_argument("--trees", type=int, default=800)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embed-only", type=int, default=0)
    ap.add_argument("--parquet-features", type=int, default=0,
                    help="1 = use the full nn_features parquet matrix (115 cols) as the base features")
    args = ap.parse_args()

    from tabpfn import TabPFNClassifier

    tr = pd.read_csv(C.INPUT / "train.csv")
    te = pd.read_csv(C.INPUT / "test.csv")
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    feats = [c for c in te.columns if c != C.ID]
    cats = [c for c in ["Gender", "Customer Type", "Type of Travel", "Class"] if c in feats]

    full = pd.concat([tr[feats], te[feats]], ignore_index=True)
    for c in cats:
        full[c] = full[c].astype("category").cat.codes
    full["Arrival Delay in Minutes"] = full["Arrival Delay in Minutes"].fillna(-1)
    Xraw = full.to_numpy(np.float32)
    cat_idx = [full.columns.get_loc(c) for c in cats]
    n_tr, n_te = len(tr), len(te)

    if args.parquet_features:
        pt = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
        pe = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
        cols = [c for c in pt.columns if c not in ("id", "fold", "satisfaction")]
        def as_num(d):
            out = d[cols].copy()
            for c in out.columns:
                if str(out[c].dtype) == "category":
                    out[c] = out[c].cat.codes
            return out.to_numpy(np.float32)
        Xbase_tr, Xbase_te = as_num(pt), as_num(pe)
        print(f"[info] parquet features: {Xbase_tr.shape[1]} cols", flush=True)
    else:
        Xbase_tr, Xbase_te = Xraw[:n_tr], Xraw[n_tr:]

    # ---- engineered blocks (already on disk, fold-safe by construction) ----
    blocks_tr, blocks_te = [], []
    if not args.embed_only and not args.parquet_features:
        ae_tr = pd.read_csv(C.ROOT / "external" / "aux_ev_features_train.csv").drop(columns=["id"])
        ae_te = pd.read_csv(C.ROOT / "external" / "aux_ev_features_test.csv").drop(columns=["id"])
        blocks_tr.append(ae_tr.to_numpy(np.float32))
        blocks_te.append(ae_te.to_numpy(np.float32))
        nn_tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
        nn_te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
        extra = [c for c in nn_tr.columns if c.startswith("om_") or c.startswith("orig_")]
        blocks_tr.append(nn_tr[extra].to_numpy(np.float32))
        blocks_te.append(nn_te[extra].to_numpy(np.float32))
        print(f"[info] engineered: aux_ev {ae_tr.shape[1]} + teacher {len(extra)}", flush=True)

    # ---- cross-fitted TabPFN embeddings (train) + averaged test embeddings ----
    emb_tr = np.zeros((n_tr, 1024), dtype=np.float16)
    emb_te = np.zeros((n_te, 1024), dtype=np.float32)
    t0 = time.time()
    for k in sorted(np.unique(folds)):
        a = np.where(folds != k)[0]
        b = np.where(folds == k)[0]
        clf = TabPFNClassifier(model_path=str(CKPT), n_estimators=1, device="cuda",
                               ignore_pretraining_limits=True, fit_mode="fit_with_cache",
                               kv_cache_precision="int8", categorical_features_indices=cat_idx)
        clf.fit(Xraw[a], y[a])
        emb_tr[b] = np.asarray(clf.get_embeddings(Xraw[b], data_source="test")).reshape(len(b), -1).astype(np.float16)
        parts = []
        for i in range(0, n_te, 50_000):
            parts.append(np.asarray(clf.get_embeddings(Xraw[n_tr + i:n_tr + i + 50_000], data_source="test")).reshape(-1, 1024))
        emb_te += np.vstack(parts) / 5.0
        print(f"[emb] fold {k} done ({time.time()-t0:.0f}s)", flush=True)
        del clf, parts

    oof = np.zeros(n_tr)
    test_pred = np.zeros(n_te)
    P = dict(objective="binary", learning_rate=args.lr, num_leaves=args.leaves, min_data_in_leaf=100,
             feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
             verbose=-1, num_threads=16, seed=args.seed)
    for k in sorted(np.unique(folds)):
        trm, vam = folds != k, folds == k
        Atr = [Xbase_tr[trm]]
        Ava = [Xbase_tr[vam]]
        Ate = [Xbase_te]
        if not args.embed_only:
            Atr += [b[trm] for b in blocks_tr]
            Ava += [b[vam] for b in blocks_tr]
            Ate += list(blocks_te)
        pca = PCA(n_components=args.pca, random_state=args.seed).fit(emb_tr[trm].astype(np.float32))
        Atr.append(pca.transform(emb_tr[trm].astype(np.float32)))
        Ava.append(pca.transform(emb_tr[vam].astype(np.float32)))
        Ate.append(pca.transform(emb_te))
        A = np.hstack(Atr)
        m = lgb.train(P, lgb.Dataset(A, y[trm]), args.trees)
        oof[vam] = m.predict(np.hstack(Ava))
        test_pred += m.predict(np.hstack(Ate)) / 5.0
        auc = roc_auc_score(y[vam], oof[vam])
        print(f"[fold {k}] AUC {auc:.6f}", flush=True)

    fm = float(np.mean([roc_auc_score(y[folds == k], oof[folds == k]) for k in np.unique(folds)]))
    print(f"[result] {args.name}: fold-mean OOF {fm:.6f} | pooled {roc_auc_score(y, oof):.6f}")
    pd.DataFrame({"id": tr[C.ID], C.TARGET: oof, C.FOLD: folds}).to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({"id": te[C.ID], C.TARGET: rankdata(test_pred) / n_te}).to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    np.save(C.ROOT / "shared" / f"oof_emb_{args.name}.npy", oof)
    np.save(C.ROOT / "shared" / f"test_emb_{args.name}.npy", test_pred)
    print(f"[write] oof/{args.name}_oof.csv + submissions/{args.name}.csv + shared/emb_*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
