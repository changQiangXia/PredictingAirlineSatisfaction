#!/usr/bin/env python3
"""Rebuild the LOOSE LR stack with per-fold rank normalisation of the member matrix.

Why: the loose stack (clean-292, sklearn LR C=0.03) is the anchor of every
candidate that ever scored >=0.96185 on the LB. Its inputs are member *logits*
whose OOF has a per-fold scale artifact (members that early-stopped on their own
validation fold - disclosed in the public manifests, never corrected). The same
artifact cost ~1e-4 in the meta layer until we switched to fold-normalised
panels (metagandalf31_fnorm, +3.6e-5/fold, 3/3 folds). The anchor never got the
fix.

Fix: rank every member column INSIDE each fold on the OOF side (each fold then
has an identical uniform distribution, so the stacker cannot key on fold
identity); test side keeps one global rank per column (test preds are
fold-averaged). Everything else is byte-identical to the loose stack:
LogisticRegression(C=0.03, default tol, lbfgs), nested evaluation.

    python src/stack_fnorm.py --out stackLfnorm_member --C 0.03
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


def load_members(names, truth, test_ids, fold_file="train_folds.csv"):
    oof, test = [], []
    for nm in names:
        prov, m = nm.split(":", 1)
        if prov == "ours":
            o = pd.read_csv(C.OOF / f"{m}_oof.csv")
            oo = truth[["id"]].merge(o[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
            tt = pd.read_csv(C.SUBMISSIONS / f"{m}.csv")["satisfaction"].to_numpy()
        else:
            oo = np.load(C.ROOT / "shared" / f"oof_{m}.npy")
            tt = np.load(C.ROOT / "shared" / f"test_{m}.npy")
        bad = ~np.isfinite(oo)
        if bad.any():
            oo[bad] = np.nanmedian(oo)
        oof.append(oo); test.append(tt)
    return oof, test


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.03)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--log", default="logs/stacklr_mega_clean331_c003.json")
    ap.add_argument("--mode", default="zfolds", choices=["raw", "zfolds", "folds", "global"],
                    help="raw=logits (loose-stack replica), zfolds=per-fold z-score of logits "
                         "(keeps magnitude, removes fold-level shift), folds=per-fold rank")
    ap.add_argument("--scale-exp", type=float, default=None,
                    help="with --mode raw: centre each column and divide by std**alpha "
                         "(alpha=0 keeps raw logits, alpha=1 reproduces the loose stack's "
                         "global standardisation). Interpolates the whole family.")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()
    names = json.load(open(C.ROOT / args.log))["members"]
    print(f"[info] {len(names)} members, mode={args.mode}, C={args.C}")

    oo, tt = load_members(names, truth, test_ids)

    def logit(p, eps=1e-6):
        p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
        return np.log(p / (1 - p))

    def norm_col(v, mode: str):
        v = np.asarray(v, dtype=float)
        if mode == "raw":
            z = logit(v)
            if args.scale_exp is None:
                return z
            sd = z.std() + 1e-12
            return (z - z.mean()) / (sd ** args.scale_exp)
        if mode.startswith("z"):
            v = logit(v)
        if mode == "global":
            return rankdata(v) / len(v)
        out = np.empty_like(v)
        for k in np.unique(folds):
            m = folds == k
            if mode == "zfolds":
                out[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-12)
            else:
                out[m] = rankdata(v[m]) / m.sum()
        return out

    Xo = np.column_stack([norm_col(v, args.mode) for v in oo])
    if args.mode == "zfolds":
        # test side: per-column global z-score (matches the fold-wise scaling
        # of the training columns as closely as a single column can)
        Xt = np.column_stack([(logit(t) - logit(t).mean()) / (logit(t).std() + 1e-12) for t in tt])
    else:
        Xt = np.column_stack([norm_col(t, "global" if args.mode != "raw" else "raw") for t in tt])

    oof = np.zeros(len(y)); test = np.zeros(len(Xt)); nested = []
    for k in sorted(np.unique(folds)):
        tr, va = folds != k, folds == k
        lr = LogisticRegression(C=args.C, max_iter=args.max_iter, solver="lbfgs")
        lr.fit(Xo[tr], y[tr])
        oof[va] = lr.predict_proba(Xo[va])[:, 1]
        test += lr.predict_proba(Xt)[:, 1] / len(np.unique(folds))
        nested.append(float(roc_auc_score(y[va], oof[va])))
        print(f"   fold {k}: {nested[-1]:.7f}", flush=True)
    print(f"[result] {args.out} nested mean-fold {np.mean(nested):.7f} | pooled {roc_auc_score(y, oof):.7f}")

    pd.DataFrame({"id": truth["id"], "satisfaction": oof, "fold": folds}).to_csv(C.OOF / f"{args.out}_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, "satisfaction": rankdata(test) / len(test)}).to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"{args.out}.json").write_text(json.dumps(
        dict(name=args.out, C=args.C, mode=args.mode, n_members=len(names),
             nested=float(np.mean(nested)), nested_folds=nested,
             pooled=float(roc_auc_score(y, oof))), indent=2))
    print(f"[saved] oof/{args.out}_oof.csv  submissions/{args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
