#!/usr/bin/env python3
"""Does pruning members help the stack generalise?

Our 106-member LR stack puts a total |weight| of 7.8 on 106 members, so the
weights cancel heavily — a classic sign of fitting noise in the member matrix.
This keeps only the top-K members by |weight| and re-measures the nested CV.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def load(manifest):
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    X, names = [], []
    for r in manifest["ours"]:
        d = pd.read_csv(C.OOF / f"{r}_oof.csv")
        o = truth[[C.ID]].merge(d[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
        if np.isnan(o).any():
            continue
        X.append(np.log(np.clip(o, 1e-6, 1 - 1e-6) / (1 - np.clip(o, 1e-6, 1 - 1e-6))))
        names.append(f"ours:{r}")
    for m in manifest["public"]:
        o = np.load(C.ROOT / "shared" / f"oof_{m}.npy")
        X.append(np.log(np.clip(o, 1e-6, 1 - 1e-6) / (1 - np.clip(o, 1e-6, 1 - 1e-6))))
        names.append(f"pub:{m}")
    return np.column_stack(X), names, y, folds


def nested_auc(Z, y, folds, Cval=0.03):
    out = []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        clf = LogisticRegression(C=Cval, max_iter=3000).fit(Z[tr], y[tr])
        out.append(roc_auc_score(y[te], clf.decision_function(Z[te])))
    return float(np.mean(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="logs/member_manifest.json")
    ap.add_argument("--weights", default="logs/stacklr_candidate_PS_stack106.json")
    args = ap.parse_args()

    manifest = json.loads((C.ROOT / args.manifest).read_text())
    X, names, y, folds = load(manifest)
    print(f"[info] members={len(names)}")
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)

    spec = json.loads((C.LOGS / args.weights.split('/')[-1]).read_text())
    w = pd.Series(spec["weights"]).reindex(names).fillna(0.0)
    order = w.abs().sort_values(ascending=False).index

    base = nested_auc(Z, y, folds)
    print(f"[baseline] all {len(names)} members: nested {base:.6f}")
    for K in [15, 25, 40, 60, 80]:
        idx = [names.index(n) for n in order[:K]]
        a = nested_auc(Z[:, idx], y, folds)
        print(f"  top-{K:<4} nested {a:.6f}  (Δ {a-base:+.6f})  |w| kept "
              f"{w[order[:K]].abs().sum():.2f}/{w.abs().sum():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
