#!/usr/bin/env python3
"""Stack a *diverse* subset of members instead of every member we have.

Cross-case playbook C4: an ensemble only gains from covariance reduction, and
members whose OOF correlation exceeds ~0.99 add nothing. With 100+ members
here almost every pair is >0.99 correlated, which is why adding members stopped
helping. This selects a low-redundancy subset first, then stacks it.

Selection: greedy max-min — start from the strongest member, repeatedly add the
member whose maximum correlation with the already-selected set is lowest, among
candidates within --auc-tol of the best single AUC.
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


def rank_matrix(cols):
    return np.column_stack([rankdata(c) / len(c) for c in cols])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="json listing member sources")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=25, help="size of the diverse subset")
    ap.add_argument("--auc-tol", type=float, default=0.0020)
    ap.add_argument("--C", type=float, default=0.03)
    args = ap.parse_args()

    spec = json.loads((C.ROOT / "logs" / args.manifest).read_text())
    ours, public = spec["ours"], spec["public"]

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()

    names, oofs, tests = [], [], []
    for r in ours:
        d = pd.read_csv(C.OOF / f"{r}_oof.csv")
        oofs.append(truth[[C.ID]].merge(d[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy())
        tests.append(pd.read_csv(C.SUBMISSIONS / f"{r}.csv")[C.TARGET].to_numpy())
        names.append(f"ours:{r}")
    for m in public:
        oofs.append(np.load(C.ROOT / "shared" / f"oof_{m}.npy"))
        tests.append(np.load(C.ROOT / "shared" / f"test_{m}.npy"))
        names.append(f"pub:{m}")
    print(f"[info] loaded {len(names)} members")

    Ro = rank_matrix(oofs)
    Rt = rank_matrix(tests)
    aucs = np.array([roc_auc_score(y, c) for c in oofs])
    best = aucs.max()
    eligible = np.where(aucs >= best - args.auc_tol)[0]
    print(f"[info] best single {best:.6f}; {len(eligible)} members within {args.auc_tol}")

    Z = (Ro - Ro.mean(0)) / (Ro.std(0) + 1e-12)
    corr = np.corrcoef(Z, rowvar=False)

    start = int(np.argmax(aucs))
    sel = [start]
    while len(sel) < min(args.k, len(eligible)):
        best_c, best_i = 1e9, None
        for i in eligible:
            if i in sel:
                continue
            mc = np.abs(corr[i, sel]).max()
            if mc < best_c:
                best_c, best_i = mc, i
        if best_i is None:
            break
        sel.append(best_i)
        if len(sel) % 10 == 0:
            print(f"   selected {len(sel)}: last max-corr {best_c:.5f} ({names[best_i]})")

    print(f"[info] subset of {len(sel)}: {[names[i] for i in sel]}")
    Zs = Z[:, sel]
    Tt = (Rt[:, sel] - Ro[:, sel].mean(0)) / (Ro[:, sel].std(0) + 1e-12)

    nested = []
    for k in sorted(np.unique(folds)):
        tr_m, te_m = folds != k, folds == k
        clf = LogisticRegression(C=args.C, max_iter=3000).fit(Zs[tr_m], y[tr_m])
        nested.append(roc_auc_score(y[te_m], clf.decision_function(Zs[te_m])))
    nested_auc = float(np.mean(nested))
    print(f"[result] diverse-subset ({len(sel)}) NESTED AUC = {nested_auc:.6f}  folds={[round(s,6) for s in nested]}")

    clf = LogisticRegression(C=args.C, max_iter=3000).fit(Zs, y)
    score = clf.decision_function(Tt)
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(score) / len(score)}) \
        .to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    print(f"[info] wrote submissions/{args.out}.csv")
    (C.LOGS / f"div_{args.out}.json").write_text(json.dumps(
        dict(subset=[names[i] for i in sel], nested_auc=nested_auc,
             singles={names[i]: float(aucs[i]) for i in sel}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
