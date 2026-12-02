#!/usr/bin/env python3
"""Sparse meta-feature selection for the stack (S5E10-8th recipe, light version).

Instead of an L2 LR over all 114 member logits, select a small subset by
non-negative least squares (NNLS) or LassoCV, then blend those. Nested protocol
identical to stack_lr: weights fitted on 4 folds, scored on the held-out fold.

    python src/stack_select.py --base logs/stacklr_candidate_TABPFN114.json --out sel114
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata
from sklearn.linear_model import LassoCV
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from stack_lr import load_members


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--space", default="logit", choices=["logit", "rank"])
    args = ap.parse_args()

    log = json.loads((C.ROOT / args.base).read_text())
    ours = [m.split(":", 1)[1] for m in log["members"] if m.startswith("ours:")]
    pub = [m.split(":", 1)[1] for m in log["members"] if m.startswith("pub:")]
    names, Xo, Xt, y, folds, test_ids = load_members(ours, pub, args.space)
    mu, sd = Xo.mean(0), Xo.std(0) + 1e-9
    Zo, Zt = (Xo - mu) / sd, (Xt - mu) / sd
    print(f"[info] members={len(names)}")

    out = {}
    for scheme in ("nnls", "lasso"):
        nested, nested_folds = [], []
        for k in sorted(np.unique(folds)):
            tr_m, te_m = folds != k, folds == k
            if scheme == "nnls":
                w, _ = nnls(Zo[tr_m], y[tr_m])
            else:
                m = LassoCV(cv=3, alphas=40, max_iter=5000, n_jobs=10, random_state=42)
                m.fit(Zo[tr_m], y[tr_m])
                w = m.coef_
            s = Zo[te_m] @ w
            nested_folds.append(float(roc_auc_score(y[te_m], s)))
            nested.append(s)
            nz = int((np.abs(w) > 1e-8).sum())
            print(f"   {scheme} fold {k}: {nested_folds[-1]:.6f}  non-zero weights={nz}", flush=True)
        nested_auc = float(np.mean(nested_folds))
        print(f"[result] {scheme} nested = {nested_auc:.6f} folds={[round(v, 6) for v in nested_folds]}")
        out[scheme] = dict(nested_auc=nested_auc, nested_folds=nested_folds)
        if scheme == "nnls":
            w_full, _ = nnls(Zo, y)
        else:
            m = LassoCV(cv=3, alphas=40, max_iter=5000, n_jobs=10, random_state=42)
            m.fit(Zo, y)
            w_full = m.coef_
        ts = Zt @ w_full
        pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(ts) / len(ts)}).to_csv(
            C.SUBMISSIONS / f"{args.out}_{scheme}.csv", index=False)
        (C.LOGS / f"stacksel_{args.out}_{scheme}.json").write_text(json.dumps(
            dict(members=names, **out[scheme],
                 weights={n: float(v) for n, v in zip(names, w_full) if abs(v) > 1e-8}),
            indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
