#!/usr/bin/env python3
"""Transductive LOOSE stack: clean-292 LR trained on 4 folds + confident pseudo-labelled test rows.

The anchor of every high-scoring candidate so far is the supervised clean-292 LR
stack. The pool-level NN families already benefit from transductive pseudo-labels
(`--pseudo` in pool_nn_stack.py); the anchor never got the same treatment. This
script gives it the fix: for each fold, train on the other four folds PLUS the
test rows whose teacher rank is in the confident tails (label 0/1). The validation
fold itself is never trained on, so the nested OOF stays honest apart from the
usual transductive caveat (the teacher saw all folds).

    python src/stack_pseudo.py --out stackL_pseudo --teacher best_18fam_d050 --conf 0.10
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from stack_fnorm import load_members


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", required=True, help="submission name used for the pseudo-labels")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--cap", type=int, default=60000)
    ap.add_argument("--C", type=float, default=0.03)
    ap.add_argument("--log", default="logs/stacklr_mega_clean331_c003.json")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()
    names = json.load(open(C.ROOT / args.log))["members"]
    print(f"[info] {len(names)} members; teacher={args.teacher} conf={args.conf}")

    oo, tt = load_members(names, truth, test_ids)

    def logit(p, eps=1e-6):
        p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
        return np.log(p / (1 - p))

    mu, sd = np.mean([logit(v) for v in oo], axis=0), None
    Loo = np.column_stack([logit(v) for v in oo])
    Ltt = np.column_stack([logit(v) for v in tt])
    mu, sd = Loo.mean(0), Loo.std(0) + 1e-9
    Zo, Zt = (Loo - mu) / sd, (Ltt - mu) / sd

    sub = pd.read_csv(C.SUBMISSIONS / f"{args.teacher}.csv")
    if "id" in sub.columns:
        sub = pd.DataFrame({"id": test_ids}).merge(sub[["id", "satisfaction"]], on="id", how="left")
    r = rankdata(sub["satisfaction"].to_numpy()) / len(sub)
    keep0 = np.where(r <= args.conf)[0]
    keep1 = np.where(r >= 1 - args.conf)[0]
    rng = np.random.default_rng(0)
    keep0 = rng.choice(keep0, size=min(len(keep0), args.cap), replace=False)
    keep1 = rng.choice(keep1, size=min(len(keep1), args.cap), replace=False)
    idx = np.concatenate([keep0, keep1])
    Xp, yp = Zt[idx], np.concatenate([np.zeros(len(keep0), dtype=int), np.ones(len(keep1), dtype=int)])
    print(f"[info] pseudo rows: {len(keep0)} neg + {len(keep1)} pos")

    oof = np.zeros(len(y)); test = np.zeros(len(Zt)); nested = []
    for k in sorted(np.unique(folds)):
        tr, va = folds != k, folds == k
        X = np.vstack([Zo[tr], Xp]); yy = np.concatenate([y[tr], yp])
        lr = LogisticRegression(C=args.C, max_iter=2000, solver="lbfgs")
        lr.fit(X, yy)
        oof[va] = lr.predict_proba(Zo[va])[:, 1]
        test += lr.predict_proba(Zt)[:, 1] / len(np.unique(folds))
        nested.append(float(roc_auc_score(y[va], oof[va])))
        print(f"   fold {k}: {nested[-1]:.7f}", flush=True)
    print(f"[result] {args.out} nested mean-fold {np.mean(nested):.7f} | pooled {roc_auc_score(y, oof):.7f}")

    pd.DataFrame({"id": truth["id"], "satisfaction": oof, "fold": folds}).to_csv(C.OOF / f"{args.out}_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, "satisfaction": rankdata(test) / len(test)}).to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"{args.out}.json").write_text(json.dumps(
        dict(name=args.out, teacher=args.teacher, conf=args.conf, C=args.C,
             nested=float(np.mean(nested)), nested_folds=nested), indent=2))
    print(f"[saved] oof/{args.out}_oof.csv  submissions/{args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
