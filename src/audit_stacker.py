#!/usr/bin/env python3
"""Audit the LR stacker: are its weights stable across folds?

If the weight vector changes a lot from fold to fold, the meta-model is fitting
noise in the member matrix, and a bagged stack (average the per-fold stacks on
the test side) should generalise better than one full-data fit.

Reports:
  * pairwise correlation of the 5 fold-wise weight vectors
  * nested AUC of the single full-fit stack vs the bagged stack
  * correlation between the two test predictions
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="logs/member_manifest.json")
    ap.add_argument("--C", type=float, default=0.03)
    ap.add_argument("--out", default="candidate_BAGGED")
    args = ap.parse_args()

    manifest = json.loads((C.ROOT / args.manifest).read_text())
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()

    Xo, Xt, names = [], [], []
    for r in manifest["ours"]:
        p = C.OOF / f"{r}_oof.csv"
        s = C.SUBMISSIONS / f"{r}.csv"
        if not p.exists() or not s.exists():
            continue
        d = pd.read_csv(p)
        o = truth[[C.ID]].merge(d[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
        if np.isnan(o).any():
            continue
        Xo.append(logit(o)); Xt.append(logit(pd.read_csv(s)[C.TARGET].to_numpy())); names.append(f"ours:{r}")
    for m in manifest["public"]:
        Xo.append(logit(np.load(C.ROOT / "shared" / f"oof_{m}.npy")))
        Xt.append(logit(np.load(C.ROOT / "shared" / f"test_{m}.npy")))
        names.append(f"pub:{m}")
    Xo = np.column_stack(Xo); Xt = np.column_stack(Xt)
    mu, sd = Xo.mean(0), Xo.std(0) + 1e-9
    Zo, Zt = (Xo - mu) / sd, (Xt - mu) / sd
    print(f"[info] members={len(names)}")

    W, test_preds, nested = [], [], []
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        clf = LogisticRegression(C=args.C, max_iter=3000).fit(Zo[tr], y[tr])
        W.append(clf.coef_[0])
        nested.append(roc_auc_score(y[te], clf.decision_function(Zo[te])))
        test_preds.append(clf.decision_function(Zt))
    W = np.array(W)
    print(f"[audit] nested AUC (single split per fold) = {np.mean(nested):.6f}")
    cc = np.corrcoef(W)
    off = cc[np.triu_indices_from(cc, 1)]
    print(f"[audit] 折间权重向量相关性：mean {off.mean():.4f}  min {off.min():.4f}")
    print(f"[audit] 权重符号一致率：{np.mean(np.sign(W) == np.sign(W[0]), axis=1).mean():.3f}")
    clf_full = LogisticRegression(C=args.C, max_iter=3000).fit(Zo, y)
    single = clf_full.decision_function(Zt)
    bagged = np.mean(test_preds, axis=0)
    print(f"[audit] 单次全量拟合 vs 折间平均的 test 预测相关性 = {np.corrcoef(single, bagged)[0,1]:.6f}")
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(bagged) / len(bagged)}).to_csv(
        C.SUBMISSIONS / f"{args.out}.csv", index=False)
    print(f"[info] wrote submissions/{args.out}.csv (bagged)")
    (C.LOGS / f"audit_{args.out}.json").write_text(json.dumps(
        dict(nested=float(np.mean(nested)), weight_corr_mean=float(off.mean()),
             weight_corr_min=float(off.min()), single_vs_bagged=float(np.corrcoef(single, bagged)[0, 1]),
             members=names), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
