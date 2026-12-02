#!/usr/bin/env python3
"""Learn the combining function over the blend components (instead of a fixed
weighted rank average).

Features: the components' rank vectors, their squares and (optionally) pairwise
products. Model: L2 logistic regression, nested 5-fold, C chosen inside the
training folds only. Compared against the fixed-weight rank average.

    python src/blend_learn.py --out blend_learn
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C

TEST = {
    "sq3": "submissions/gpu_sq10_c03.csv",
    "lgbm3": "submissions/stack_lgbm3_member.csv",
    "lgbm2": "submissions/stack_lgbm2_member.csv",
    "tanh": "submissions/gpu_tanh_c01.csv",
    "rank": "submissions/stack_rank_member_member.csv",
    "cube10": "submissions/gpu_cube10_c01.csv",
    "sq15": "submissions/gpu_sq15_c01.csv",
    "loose": "submissions/mega_clean331_c003.csv",
    "tpf15x3": "submissions/gpu_clean293_tpf15x3.csv",
}
OOF = {
    "sq3": "oof/gpu_sq10_c03_gpu_oof.csv",
    "lgbm3": "oof/stack_lgbm3_member_oof.csv",
    "lgbm2": "oof/stack_lgbm2_member_oof.csv",
    "tanh": "oof/gpu_tanh_c01_gpu_oof.csv",
    "rank": "oof/stack_rank_member_member_oof.csv",
    "cube10": "oof/gpu_cube10_c01_gpu_oof.csv",
    "sq15": "oof/gpu_sq15_c01_gpu_oof.csv",
    "loose": "oof/clean292_member_member_oof.csv",
    "tpf15x3": "oof/gpu_clean293_tpf15x3_gpu_oof.csv",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quad", action="store_true", help="add squared terms")
    ap.add_argument("--inter", action="store_true", help="add pairwise products")
    ap.add_argument("--cs", nargs="*", type=float, default=[0.03, 0.1, 0.3, 1.0])
    args = ap.parse_args()

    y = pd.read_csv(C.INPUT / "train.csv", usecols=[C.TARGET])[C.TARGET] \
        .astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    names = []
    RO, RT = [], []
    for k in TEST:
        o = rankdata(pd.read_csv(C.ROOT / OOF[k])[C.TARGET].to_numpy()) / len(y)
        t = rankdata(pd.read_csv(C.ROOT / TEST[k])[C.TARGET].to_numpy()) / len(test_ids)
        names.append(k)
        RO.append(o)
        RT.append(t)
        print(f"[info] {k:9s} OOF {roc_auc_score(y, o):.7f}")
    ZO = np.column_stack(RO)
    ZT = np.column_stack(RT)
    mu, sd = ZO.mean(0), ZO.std(0) + 1e-12
    ZO = (ZO - mu) / sd
    ZT = (ZT - mu) / sd
    feats = list(names)
    cols_o, cols_t = [ZO], [ZT]
    if args.quad:
        cols_o.append(ZO ** 2)
        cols_t.append(ZT ** 2)
        feats += [f"{n}^2" for n in names]
    if args.inter:
        inter_o = [ZO[:, i] * ZO[:, j] for i, j in itertools.combinations(range(len(names)), 2)]
        inter_t = [ZT[:, i] * ZT[:, j] for i, j in itertools.combinations(range(len(names)), 2)]
        cols_o.append(np.column_stack(inter_o))
        cols_t.append(np.column_stack(inter_t))
        feats += [f"{names[i]}*{names[j]}" for i, j in itertools.combinations(range(len(names)), 2)]
    Xo = np.hstack(cols_o)
    Xt = np.hstack(cols_t)
    print(f"[info] design matrix: {Xo.shape[1]} columns")

    # nested CV over folds; C chosen on the training folds only
    oof_pred = np.zeros(len(y))
    picks = []
    for k in sorted(np.unique(folds)):
        tr, va = folds != k, folds == k
        best, best_c = -1, None
        for c in args.cs:
            inner = np.zeros(tr.sum())
            # inner split: use the other folds' structure (leave-one-fold-out inside train)
            sub_folds = folds[tr]
            for kk in sorted(np.unique(sub_folds)):
                itr, iva = sub_folds != kk, sub_folds == kk
                m = LogisticRegression(C=c, max_iter=3000).fit(Xo[tr][itr], y[tr][itr])
                inner[iva] = m.decision_function(Xo[tr][iva])
            a = roc_auc_score(y[tr], inner)
            if a > best:
                best, best_c = a, c
        m = LogisticRegression(C=best_c, max_iter=3000).fit(Xo[tr], y[tr])
        oof_pred[va] = m.decision_function(Xo[va])
        picks.append(best_c)
        print(f"  fold {k}: chose C={best_c}")
    auc = roc_auc_score(y, oof_pred)
    print(f"[result] learned combiner nested OOF = {auc:.7f} (fixed-weight blend 0.9625347)")
    m = LogisticRegression(C=float(np.median(picks)), max_iter=3000).fit(Xo, y)
    test_pred = m.decision_function(Xt)
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(test_pred) / len(test_pred)}) \
        .to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"blendlearn_{args.out}.json").write_text(json.dumps(
        dict(features=feats, nested_auc=auc, fold_C=picks,
             weights=dict(zip(feats, m.coef_[0].tolist()))), indent=2))
    print(f"[info] wrote submissions/{args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
