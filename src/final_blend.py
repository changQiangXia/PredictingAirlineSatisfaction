#!/usr/bin/env python3
"""Final blend: our stack (with test predictions) x a public ensemble whose
members we only have out-of-fold, blended at a weight chosen on nested OOF.

Group A: members with BOTH oof and test predictions (ours, golem, megayak,
         Demidov, najiama) -> a logistic stack we can apply to test.
Group B: members with OOF only (goodpjw2008's 38 member matrix) -> a logistic
         stack we can score but not apply. Its test-side stand-in is that
         author's own published submission.csv.

The mixing weight between the two ensembles is chosen on nested OOF, then
applied to (A's test stack) vs (B's submission file).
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


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def load(ours, public_oof_test, public_oof_only):
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()

    A_oof, A_test, A_names = [], [], []
    for r in ours:
        d = pd.read_csv(C.OOF / f"{r}_oof.csv")
        o = truth[[C.ID]].merge(d[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
        t = pd.read_csv(C.SUBMISSIONS / f"{r}.csv")[C.TARGET].to_numpy()
        A_oof.append(o); A_test.append(t); A_names.append(f"ours:{r}")
    for m in public_oof_test:
        A_oof.append(np.load(C.ROOT / "shared" / f"oof_{m}.npy"))
        A_test.append(np.load(C.ROOT / "shared" / f"test_{m}.npy"))
        A_names.append(f"pub:{m}")

    B_oof, B_names = [], []
    d = pd.read_csv(C.ROOT / "kernel_out" / "goj" / "oof_members.csv")
    for c in d.columns:
        if c in ("id", "fold", "satisfaction"):
            continue
        B_oof.append(d[c].to_numpy()); B_names.append(f"goj:{c}")
    for m in public_oof_only:
        B_oof.append(np.load(C.ROOT / "shared" / f"oof_{m}.npy"))
        B_names.append(f"pub:{m}")

    return (np.column_stack([logit(v) for v in A_oof]),
            np.column_stack([logit(v) for v in A_test]), A_names,
            np.column_stack([logit(v) for v in B_oof]), B_names,
            y, folds, test_ids)


def nested_lr(X, y, folds, Cval):
    """Out-of-fold predictions of a logistic stack."""
    oof = np.zeros(len(y))
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        clf = LogisticRegression(C=Cval, max_iter=3000).fit(X[tr], y[tr])
        oof[te] = clf.decision_function(X[te])
    return oof


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", nargs="+", required=True)
    ap.add_argument("--public-oof-test", nargs="*", default=[])
    ap.add_argument("--public-oof-only", nargs="*", default=[])
    ap.add_argument("--b-submission", required=True, help="csv used as group B's test-side stand-in")
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.1)
    args = ap.parse_args()

    XA, TA, namesA, XB, namesB, y, folds, test_ids = load(
        args.ours, args.public_oof_test, args.public_oof_only)
    print(f"[info] group A = {len(namesA)} members (oof+test) | group B = {len(namesB)} members (oof only)")

    XA = (XA - XA.mean(0)) / (XA.std(0) + 1e-9)
    TA = (TA - XA.mean(0)) / (XA.std(0) + 1e-9)
    XB = (XB - XB.mean(0)) / (XB.std(0) + 1e-9)

    a_oof = nested_lr(XA, y, folds, args.C)
    b_oof = nested_lr(XB, y, folds, args.C)
    print(f"[info] A nested AUC = {roc_auc_score(y, a_oof):.6f}")
    print(f"[info] B nested AUC = {roc_auc_score(y, b_oof):.6f}")

    ra, rb = rankdata(a_oof), rankdata(b_oof)
    best = (0.0, 0.0)
    for w in np.arange(0, 1.0001, 0.02):
        s = roc_auc_score(y, w * ra + (1 - w) * rb)
        if s > best[0]:
            best = (s, w)
    print(f"[result] nested blend AUC = {best[0]:.6f} at w_A = {best[1]:.2f}")

    clfA = LogisticRegression(C=args.C, max_iter=3000).fit(XA, y)
    a_test = clfA.decision_function(TA)

    b_sub = pd.read_csv(args.b_submission)
    b_sub = pd.DataFrame({C.ID: test_ids}).merge(b_sub, on=C.ID, how="left")
    assert b_sub[C.TARGET].notna().all()
    b_test = b_sub[C.TARGET].to_numpy()

    w = best[1]
    final = w * rankdata(a_test) / len(a_test) + (1 - w) * rankdata(b_test) / len(b_test)
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(final) / len(final)}) \
        .to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    print(f"[info] wrote submissions/{args.out}.csv")
    (C.LOGS / f"final_{args.out}.json").write_text(json.dumps(
        dict(A=namesA, B=namesB, a_nested=roc_auc_score(y, a_oof),
             b_nested=roc_auc_score(y, b_oof), blend=best[0], w_A=w,
             b_source=args.b_submission), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
