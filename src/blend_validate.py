#!/usr/bin/env python3
"""Nested validation of the hill-climb blend.

Blend weights are fitted on OOF predictions, so the blend itself is a learned
layer that can overfit its own search surface. This script refits the weights
on four folds and scores the held-out fold, which is the only honest estimate
of what the blend will do on unseen data.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from blend import hill_climb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--n-steps", type=int, default=60)
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    oof, folds, y = {}, None, None
    for r in args.runs:
        p = C.OOF / f"{r}_oof.csv"
        if not p.exists():
            print(f"[skip] {r}")
            continue
        d = pd.read_csv(p)
        if y is None:
            y = d[[C.ID]].merge(truth, on=C.ID, how="left")[C.TARGET] \
                  .astype(str).str.lower().eq("true").astype(int).to_numpy()
            folds = d[C.FOLD].to_numpy()
        oof[r] = rankdata(d[C.TARGET].to_numpy()) / len(d)

    print(f"[info] models={len(oof)} rows={len(y)}")
    singles = {k: roc_auc_score(y, v) for k, v in oof.items()}
    best_single_name = max(singles, key=singles.get)
    print("[info] single-model OOF AUC:")
    for k in sorted(singles, key=lambda k: -singles[k]):
        print(f"   {k:<28} {singles[k]:.6f}")

    full_blend_oof, weights, full_auc = hill_climb(y, oof, n_steps=args.n_steps, step=args.step)
    print(f"[info] in-sample blend OOF AUC = {full_auc:.6f} "
          f"(weights fitted on all folds -> optimistic)")

    nested_scores = []
    for k in sorted(np.unique(folds)):
        train_mask = folds != k
        test_mask = folds == k
        sub = {name: v[train_mask] for name, v in oof.items()}
        _, w_k, _ = hill_climb(y[train_mask], sub, n_steps=args.n_steps, step=args.step)
        blended = sum(oof[name][test_mask] * wk for name, wk in w_k.items())
        s = roc_auc_score(y[test_mask], blended)
        nested_scores.append(s)
        print(f"   fold {k}: blend {s:.6f} | best single "
              f"{max(roc_auc_score(y[test_mask], oof[n][test_mask]) for n in oof):.6f}")

    nested = float(np.mean(nested_scores))
    print(f"[result] nested blend AUC = {nested:.6f}  "
          f"(best single = {singles[best_single_name]:.6f}, "
          f"delta = {nested - singles[best_single_name]:+.6f})")

    out = dict(runs=list(oof), singles=singles, in_sample_blend_auc=full_auc,
               in_sample_weights=weights, nested_blend_auc=nested,
               nested_folds=nested_scores, best_single=best_single_name,
               best_single_auc=singles[best_single_name],
               delta_vs_best_single=nested - singles[best_single_name])
    (C.LOGS / "blend_validation.json").write_text(json.dumps(out, indent=2, default=str))
    print("[info] wrote logs/blend_validation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
