#!/usr/bin/env python3
"""Nested validation of the blend-weight search.

For each outer fold k: run the weight search (random + coordinate refinement)
using ONLY the other four folds' OOF rows, then score the resulting weights on
fold k. Comparing that to the best single component's fold-k AUC tells us
whether the OOF gain from blending survives honest re-selection.

    python src/blend_nested.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from blend_opt import POOL


def search(M: np.ndarray, y: np.ndarray, iters=150, alpha=0.35, seed=0, rounds=4, step=0.05):
    n = M.shape[1]
    rng = np.random.default_rng(seed)
    best_w = np.ones(n) / n
    best = roc_auc_score(y, M @ best_w)
    for _ in range(iters):
        w = rng.dirichlet(np.full(n, alpha))
        a = roc_auc_score(y, M @ w)
        if a > best:
            best, best_w = a, w
    for _ in range(rounds):
        improved = False
        for i in range(n):
            for d in (+step, -step):
                w = best_w.copy()
                w[i] = max(0.0, w[i] + d)
                if w.sum() <= 0:
                    continue
                w /= w.sum()
                a = roc_auc_score(y, M @ w)
                if a > best + 1e-9:
                    best, best_w, improved = a, w, True
        if not improved:
            break
    return best_w, best


def main() -> int:
    import os

    y = pd.read_csv(C.INPUT / "train.csv", usecols=[C.TARGET])[C.TARGET] \
        .astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    names, O = [], []
    for k, (tp, op) in POOL.items():
        if not (os.path.exists(C.ROOT / tp) and os.path.exists(C.ROOT / op)):
            continue
        o = pd.read_csv(C.ROOT / op)[C.TARGET].to_numpy()
        names.append(k)
        O.append(rankdata(o) / len(o))
    M = np.column_stack(O)
    print(f"[info] {len(names)} components")

    singles = np.array([roc_auc_score(y, M[:, i]) for i in range(len(names))])
    top_i = int(np.argmax(singles))
    print(f"[info] best single component on full OOF: {names[top_i]} {singles[top_i]:.7f}")

    rows = []
    for k in sorted(np.unique(folds)):
        tr = folds != k
        va = folds == k
        w, insample = search(M[tr], y[tr], seed=100 + int(k))
        blend_va = roc_auc_score(y[va], M[va] @ w)
        single_va = roc_auc_score(y[va], M[va, top_i])
        rows.append(dict(fold=int(k), single=single_va, blend=blend_va, delta=blend_va - single_va))
        print(f"  fold {k}: single {single_va:.6f} | blend {blend_va:.6f} | delta {blend_va-single_va:+.2e}")
    df = pd.DataFrame(rows)
    m = df["delta"].mean()
    se = df["delta"].std(ddof=1) / np.sqrt(len(df))
    print(f"[result] nested blend delta = {m:+.2e} (SE {se:.2e}, {m/se:.2f} SE), "
          f"folds up {int((df['delta']>0).sum())}/{len(df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
