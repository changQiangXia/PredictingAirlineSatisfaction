#!/usr/bin/env python3
"""Blend our own models together with the public frozen-fold OOF library.

Sources
  ours   : oof/<run>_oof.csv  (same frozen folds, seed 42, train.csv order)
  public : shared/oof_{a..n}.npy + shared/test_{a..n}.npy
           (dariushafshar/s6e10-golem-oof-library, verified: identical folds,
            AUC reproduces to 0.000000, no NaN)

Procedure
  * rank-transform every member (AUC only cares about ordering)
  * hill-climb weights on OOF, as in blend.py
  * nested check: refit weights on 4 folds, score the held-out fold, so the
    reported number is not the search surface itself
  * write submissions/<out>.csv
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def hill_climb(y, pool: dict, folds, n_steps=60, step=0.05, verbose=True):
    names = sorted(pool, key=lambda k: -roc_auc_score(y, pool[k]))
    if verbose:
        print("[info] single-model OOF AUC (descending):")
        for n in names:
            print(f"   {n:<34} {roc_auc_score(y, pool[n]):.6f}")

    current = pool[names[0]].copy()
    weights = {names[0]: 1.0}
    best = roc_auc_score(y, current)
    for _ in range(n_steps):
        cand_best, cand_name = best, None
        for n in names:
            s = roc_auc_score(y, current * (1 - step) + pool[n] * step)
            if s > cand_best + 1e-9:
                cand_best, cand_name = s, n
        if cand_name is None:
            break
        current = current * (1 - step) + pool[cand_name] * step
        for k in weights:
            weights[k] *= (1 - step)
        weights[cand_name] = weights.get(cand_name, 0.0) + step
        best = cand_best
    total = sum(weights.values())
    return current, {k: v / total for k, v in weights.items()}, best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", nargs="*", default=[])
    ap.add_argument("--public", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--n-steps", type=int, default=60)
    ap.add_argument("--no-nested", action="store_true")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()

    folds = None
    pool_oof, pool_test, loaded = {}, {}, []
    for r in args.ours:
        p = C.OOF / f"{r}_oof.csv"
        if not p.exists():
            print(f"[skip] ours:{r} (no OOF)")
            continue
        d = pd.read_csv(p)
        if folds is None:
            f = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.ID, C.FOLD])
            folds = f[C.FOLD].to_numpy()
        o = truth[[C.ID]].merge(d[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
        t = C.SUBMISSIONS / f"{r}.csv"
        td = pd.read_csv(t)
        pool_oof[f"ours:{r}"] = rankdata(o) / len(o)
        pool_test[f"ours:{r}"] = rankdata(td[C.TARGET].to_numpy()) / len(td)
        loaded.append(f"ours:{r}")

    for m in args.public:
        o = np.load(C.ROOT / "shared" / f"oof_{m}.npy")
        t = np.load(C.ROOT / "shared" / f"test_{m}.npy")
        if len(o) != len(y) or len(t) != len(test_ids):
            print(f"[skip] public:{m} bad length")
            continue
        pool_oof[f"pub:{m}"] = rankdata(o) / len(o)
        pool_test[f"pub:{m}"] = rankdata(t) / len(t)
        loaded.append(f"pub:{m}")

    print(f"[info] pool = {len(loaded)} members ({len(args.ours)} ours + {len(args.public)} public)")

    blend_oof, weights, in_sample = hill_climb(y, pool_oof, folds, args.n_steps, args.step)
    print(f"[info] in-sample blend OOF AUC = {in_sample:.6f} (optimistic)")

    if not args.no_nested:
        nested = []
        for k in sorted(np.unique(folds)):
            tr_m, te_m = folds != k, folds == k
            sub = {n: v[tr_m] for n, v in pool_oof.items()}
            _, w_k, _ = hill_climb(y[tr_m], sub, folds[tr_m], args.n_steps, args.step, verbose=False)
            s = roc_auc_score(y[te_m], sum(pool_oof[n][te_m] * wk for n, wk in w_k.items()))
            nested.append(s)
            print(f"   fold {k}: {s:.6f}")
        print(f"[result] NESTED blend AUC = {float(np.mean(nested)):.6f}")

    test_blend = sum(pool_test[k] * w for k, w in weights.items())
    out = pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(test_blend) / len(test_blend)})
    out.to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    print(f"[info] wrote submissions/{args.out}.csv")

    print("[info] weights:", json.dumps({k: round(v, 4) for k, v in
                                         sorted(weights.items(), key=lambda kv: -kv[1])}, indent=0))
    (C.LOGS / f"mega_{args.out}.json").write_text(json.dumps(
        dict(pool=loaded, weights=weights, in_sample=in_sample), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
