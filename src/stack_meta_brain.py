#!/usr/bin/env python3
"""Level-2 stacker with an "original-data meta-brain" block.

Public intel (amanatar, 2026-10-08, "Frontier Megastack + The Original-Data
Meta-Brain"): besides the member logits, feed the stacker 24 columns computed
from the CC0 original airline survey **only** (no competition labels):

  * 22 per-value satisfaction-rate lookups (one per feature + one 3-way combo),
    logit-transformed;
  * 2 logits from models fitted on the original rows only.

Those columns are identical in every fold, so they are fold-safe; the linear
stacker can then apply feature-value-specific corrections to the member blend.

We reuse the feature table already on disk (`nn_features2_*.parquet`):
  - `om_*`                        -> the 22 lookup rates (probabilities)
  - `orig_logit`, `origb_logit`   -> the 2 original-only model logits

Usage:
    python src/stack_meta_brain.py --base logs/stacklr_mega_c0.03.json \
        --out mega323brain_c003 --C 0.03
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
from stack_lr import load_members

OM_PREFIX = "om_"
EXTRA_LOGS = ["orig_logit", "origb_logit"]


def meta_block(feat_file: str, om_cols: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    d = pd.read_parquet(C.ROOT / feat_file)
    om = [c for c in d.columns if c.startswith(OM_PREFIX)] if om_cols is None else om_cols
    cols = om + EXTRA_LOGS
    missing = [c for c in cols if c not in d.columns]
    assert not missing, f"{feat_file} missing columns {missing}"
    M = d[cols].to_numpy(np.float64)
    # lookup rates are probabilities -> logit; the two model columns are already logits
    n_om = len(om)
    P = np.clip(M[:, :n_om], 1e-4, 1 - 1e-4)
    M[:, :n_om] = np.log(P / (1 - P))
    M = np.clip(np.nan_to_num(M, nan=0.0), -30, 30)
    return M.astype(np.float64), cols


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="stacklr_*.json whose members we reuse")
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.03)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--meta-only", action="store_true", help="drop member columns (debug)")
    args = ap.parse_args()

    log = json.loads((C.ROOT / args.base).read_text())
    ours = [m.split(":", 1)[1] for m in log["members"] if m.startswith("ours:")]
    pub = [m.split(":", 1)[1] for m in log["members"] if m.startswith("pub:")]

    names, Xo, Xt, y, folds, test_ids = load_members(ours, pub, "logit", args.fold_file)
    Mo, mcols = meta_block("nn_features2_train.parquet")
    om_cols = [c for c in mcols if c.startswith(OM_PREFIX)]
    Mt, _ = meta_block("nn_features2_test.parquet", om_cols)
    assert len(Mo) == len(y) and len(Mt) == len(test_ids), "meta block length mismatch"
    if args.meta_only:
        Xo, Xt, names = Mo, Mt, mcols
    else:
        Xo = np.hstack([Xo, Mo])
        Xt = np.hstack([Xt, Mt])
        names = names + [f"meta:{c}" for c in mcols]
    print(f"[info] members={len(names) - len(mcols)} + meta={len(mcols)} = {len(names)} columns", flush=True)

    mu, sd = Xo.mean(0), Xo.std(0) + 1e-9
    Zo, Zt = (Xo - mu) / sd, (Xt - mu) / sd

    def make_clf():
        return LogisticRegression(C=args.C, max_iter=args.max_iter, tol=args.tol)

    nested, nested_scores = [], np.zeros(len(y))
    for k in sorted(np.unique(folds)):
        tr_m, te_m = folds != k, folds == k
        clf = make_clf().fit(Zo[tr_m], y[tr_m])
        s = clf.decision_function(Zo[te_m])
        nested_scores[te_m] = s
        nested.append(roc_auc_score(y[te_m], s))
    nested_auc = float(np.mean(nested))
    print(f"[result] NESTED meta-brain stack AUC = {nested_auc:.6f} "
          f"fold_aucs={[round(s, 6) for s in nested]}", flush=True)

    clf = make_clf().fit(Zo, y)
    in_sample = float(roc_auc_score(y, clf.decision_function(Zo)))
    w = pd.Series(clf.coef_[0], index=names)
    meta_w = w[[n for n in names if n.startswith("meta:")]]
    print("[info] largest meta weights:")
    print(meta_w.reindex(meta_w.abs().sort_values(ascending=False).index).head(10).to_string())

    test_score = clf.decision_function(Zt)
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(test_score) / len(test_score)}) \
        .to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"stacklr_{args.out}.json").write_text(json.dumps(
        dict(members=names, nested_auc=nested_auc, in_sample=in_sample,
             nested_folds=[float(v) for v in nested], weights=w.to_dict()),
        indent=2, default=str))
    print(f"[info] wrote submissions/{args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
