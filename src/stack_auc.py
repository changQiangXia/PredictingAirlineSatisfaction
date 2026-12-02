#!/usr/bin/env python3
"""AUC-direct member fusion (S6E9-2nd recipe, light version).

stack_lr fits weights by minimising log-loss on member logits. This script
instead searches weights that maximise AUC directly (coordinate ascent on a
subsample, verified on the full fold), which can pay off when members are
calibration-inconsistent (S6E9 2nd reported +1.62u over log-loss stacking).

Protocol is the same nested one we use everywhere: weights are fitted on 4
folds and scored on the held-out fold, so the reported number is honest.

    python src/stack_auc.py --ours <...> --public <...> --out candidate_AUC114
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", nargs="*", default=[])
    ap.add_argument("--public", nargs="*", default=[])
    ap.add_argument("--base", default=None,
                    help="stacklr_*.json to reuse as the member list (extra --ours/--public still apply)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.03)
    ap.add_argument("--space", default="logit", choices=["logit", "rank"])
    ap.add_argument("--sub", type=int, default=150_000, help="subsample size for the search")
    ap.add_argument("--steps", nargs="*", type=float, default=[0.2, 0.05, 0.02, 0.01])
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--fold-file", default="train_folds.csv")
    args = ap.parse_args()

    ours, public = list(args.ours), list(args.public)
    if args.base:
        log = json.loads((C.ROOT / args.base).read_text())
        ours = [m.split(":", 1)[1] for m in log["members"] if m.startswith("ours:")] + ours
        public = [m.split(":", 1)[1] for m in log["members"] if m.startswith("pub:")] + public

    names, Xo, Xt, y, folds, test_ids = _load(ours, public, args.space, args.fold_file)
    print(f"[info] members={len(names)} space={args.space}")
    mu, sd = Xo.mean(0), Xo.std(0) + 1e-9
    Zo, Zt = (Xo - mu) / sd, (Xt - mu) / sd

    rng = np.random.default_rng(42)
    nested = []
    for k in sorted(np.unique(folds)):
        tr_m, te_m = folds != k, folds == k
        w = _fit_weights(Zo[tr_m], y[tr_m], rng, args)
        nested.append(roc_auc_score(y[te_m], Zo[te_m] @ w))
        print(f"   fold {k}: {nested[-1]:.6f}", flush=True)
    nested_auc = float(np.mean(nested))
    print(f"[result] NESTED AUC-direct stack = {nested_auc:.6f} "
          f"folds={[round(v, 6) for v in nested]}")

    w = _fit_weights(Zo, y, rng, args)
    test_score = Zt @ w
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(test_score) / len(test_score)}) \
        .to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"stackauc_{args.out}.json").write_text(json.dumps(
        dict(members=names, nested_auc=nested_auc, nested_folds=[float(v) for v in nested],
             weights=dict(zip(names, w.tolist()))), indent=2))
    print(f"[info] wrote submissions/{args.out}.csv")
    return 0


def _load(ours, public, space, fold_file):
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()

    oof, test, names = [], [], []
    for r in ours:
        p = C.OOF / f"{r}_oof.csv"
        if not p.exists():
            print(f"[skip] ours:{r}")
            continue
        d = pd.read_csv(p)
        o = truth[[C.ID]].merge(d[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
        t = pd.read_csv(C.SUBMISSIONS / f"{r}.csv")[C.TARGET].to_numpy()
        oof.append(o); test.append(t); names.append(f"ours:{r}")
    for m in public:
        oof.append(np.load(C.ROOT / "shared" / f"oof_{m}.npy"))
        test.append(np.load(C.ROOT / "shared" / f"test_{m}.npy"))
        names.append(f"pub:{m}")

    def logit(p, eps=1e-6):
        p = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
        return np.log(p / (1 - p))

    if space == "rank":
        Xo = np.column_stack([rankdata(o) / len(o) for o in oof])
        Xt = np.column_stack([rankdata(t) / len(t) for t in test])
    else:
        Xo = np.column_stack([logit(o) for o in oof])
        Xt = np.column_stack([logit(t) for t in test])
    return names, Xo, Xt, y, folds, test_ids


def _fit_weights(Z, y, rng, args):
    clf = LogisticRegression(C=args.C, max_iter=2000, solver="lbfgs", n_jobs=10)
    clf.fit(Z, y)
    w = clf.coef_[0].astype(np.float64).copy()
    n = len(Z)
    idx = rng.choice(n, min(args.sub, n), replace=False)
    Zs, ys = Z[idx], y[idx]
    best = roc_auc_score(ys, Zs @ w)
    for step in args.steps:
        for _ in range(args.passes):
            improved = False
            order = rng.permutation(len(w))
            for i in order:
                for delta in (step, -step):
                    w[i] += delta
                    s = roc_auc_score(ys, Zs @ w)
                    if s > best:
                        best = s
                        improved = True
                        break
                    w[i] -= delta
            if not improved:
                break
    return w


if __name__ == "__main__":
    raise SystemExit(main())
