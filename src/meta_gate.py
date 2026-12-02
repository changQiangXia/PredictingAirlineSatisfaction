#!/usr/bin/env python3
"""Local improvement on the public 'compose + disagreement gate' structure.

Instead of hand-set weights, learn a small nonlinear meta model on our member
pool: per-member ranks + disagreement statistics -> satisfaction.  Nested 5-fold
so the reported OOF is honest, and compared against a logistic-regression stack.

    python src/meta_gate.py --name meta_gate_v1
"""

from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C

MEMBERS = [
    ("oof/mix_s31_25_oof.csv", "csv"),
    ("oof/lgbm15_core_oof.csv", "csv"),
    ("oof/xgb15_core_oof.csv", "csv"),
    ("oof/ftpfn_fd10_full_oof.csv", "csv"),
    ("oof/ab_pfn_catfd10_oof.csv", "csv"),
    ("shared/oof_tfm_kumolarge.npy", "npy"),
    ("shared/oof_tfm_tabpfn35.npy", "npy"),
    ("shared/oof_nj_nj04.npy", "npy"),
    ("newpub/atlas23/own_cv_stack_181_oof.npy", "npy"),
]


def pct(v):
    return (rankdata(np.asarray(v, float)) - 0.5) / len(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="meta_gate_v1")
    ap.add_argument("--exclude", default="", help="comma-separated substrings of member paths to drop")
    args = ap.parse_args()
    tr = pd.read_csv(C.INPUT / "train.csv", usecols=["id", C.TARGET])
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()

    cols = []
    drops = [s for s in args.exclude.split(",") if s]
    for path, kind in MEMBERS:
        if any(d in path for d in drops):
            print("[drop]", path)
            continue
        p = C.ROOT / path
        if kind == "csv":
            d = pd.read_csv(p)
            col = [c for c in d.columns if c not in ("id", "fold")][0]
            v = d.set_index("id")[col].reindex(tr["id"]).to_numpy()
        else:
            v = np.load(p)
        cols.append(pct(v))
    M = np.column_stack(cols)
    stats = np.column_stack([M.mean(1), M.std(1), M.min(1), M.max(1), M.max(1) - M.min(1)])
    F = np.hstack([M, stats])
    print(f"[info] {M.shape[1]} members -> {F.shape[1]} meta features", flush=True)

    def nested(fit_predict, name):
        oof = np.zeros(len(y))
        for k in np.unique(folds):
            a, b = folds != k, folds == k
            oof[b] = fit_predict(F[a], y[a], F[b])
        fm = float(np.mean([roc_auc_score(y[folds == k], oof[folds == k]) for k in np.unique(folds)]))
        print(f"[{name:10s}] fold-mean {fm:.6f} | pooled {roc_auc_score(y, oof):.6f}", flush=True)
        return fm, oof

    def lr_fit(Xa, ya, Xb):
        m = LogisticRegression(C=0.03, max_iter=3000).fit(Xa, ya)
        return m.decision_function(Xb)

    P = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=500,
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
             verbose=-1, num_threads=16, seed=0)
    def gbm_fit(Xa, ya, Xb):
        m = lgb.train(P, lgb.Dataset(Xa, ya), 400)
        return m.predict(Xb)

    fm_lr, _ = nested(lr_fit, "LR")
    fm_gb, oof_gb = nested(gbm_fit, "LGBM")
    pd.DataFrame({"id": tr["id"], C.TARGET: pct(oof_gb), C.FOLD: folds}).to_csv(C.OOF / f"{args.name}_oof.csv", index=False)

    # ---- test side: same features, meta model fit on the full OOF ----
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()
    tcols = []
    for path, kind in MEMBERS:
        if kind == "csv":
            name = path.split("/")[-1].replace("_oof.csv", "")
            d = pd.read_csv(C.SUBMISSIONS / f"{name}.csv")
            v = d.set_index("id")[C.TARGET].reindex(test_ids).to_numpy()
        else:
            tpath = path.replace("/oof_", "/test_").replace("_oof.npy", "_test.npy")
            v = np.load(C.ROOT / tpath)
        tcols.append(pct(v))
    Mt = np.column_stack(tcols)
    Ft = np.hstack([Mt, np.column_stack([Mt.mean(1), Mt.std(1), Mt.min(1), Mt.max(1), Mt.max(1) - Mt.min(1)])])
    meta = lgb.train(P, lgb.Dataset(F, y), 400)
    pred = meta.predict(Ft)
    pd.DataFrame({"id": test_ids, C.TARGET: pct(pred)}).to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    print(f"[write] oof/{args.name}_oof.csv + submissions/{args.name}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
