#!/usr/bin/env python3
"""Family-consensus stacker: average members inside each source family, then
fit the L2 logistic regression on the family means (optionally + raw members).

Public intel (amanatar 2026-10-08, arm D "hierarch"): with ~200 correlated
members, a two-stage consensus (one stack per source family, then a stack over
the family logits) is a different bias/variance point than the flat fit.

The pools carry member provenance in the name, so the grouping is free.

Usage:
    python src/stack_family.py --base logs/stacklr_mega324rbS5_c003.json \
        --out fam325_c003 --C 0.3
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from stack_lr import load_members

PUB_RULES = [
    (r"^cd_gp_", "gp"), (r"^cd_sa_", "sa"), (r"^ch2_", "sa"),
    (r"^cd_gl_|^g5_|^[a-g]$", "golem"),
    (r"^cd_mg_|^mg_|^mgh_", "yak"),
    (r"^cd_mi_", "mi"), (r"^cd_meh_", "meh"), (r"^cd_pfn_|^tabpfn\d", "pfn"),
    (r"^cd_th_|^thr_", "th"), (r"^cd_wx_", "wx"),
    (r"^cd_nj_|^nj_|^najiama|^njrb", "nj"),
    (r"^tfm_", "tfm"), (r"^forge_", "forge"), (r"^bp_", "bp"),
    (r"^arh_", "arh"), (r"^sad_", "sad"), (r"^goj_", "goj"),
    (r"^tpf_", "tpf"), (r"^dem$", "dem"),
]
OURS_RULES = [
    (r"^lgbm", "lgbm"), (r"^cat", "cat"), (r"^realmlp|^rmlp|^rmd", "realmlp"),
    (r"^tabm", "tabm"), (r"^tpf|^tabpfn", "tabpfn"), (r"^rfe", "rfe"),
    (r"^hgb", "hgb"), (r"^et", "et"), (r"^pseudo|^ftt|^smoke", "misc"),
]


def family_of(member: str) -> str:
    prov, name = member.split(":", 1)
    if prov == "ours":
        for pat, tag in OURS_RULES:
            if re.match(pat, name):
                return f"ours_{tag}"
        return "ours_misc"
    for pat, tag in PUB_RULES:
        if re.match(pat, name):
            return f"pub_{tag}"
    return "pub_other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--keep-members", action="store_true",
                    help="append the raw member logits after the family means")
    args = ap.parse_args()

    log = json.loads((C.ROOT / args.base).read_text())
    ours = [m.split(":", 1)[1] for m in log["members"] if m.startswith("ours:")]
    pub = [m.split(":", 1)[1] for m in log["members"] if m.startswith("pub:")]
    names, Xo, Xt, y, folds, test_ids = load_members(ours, pub, "logit", args.fold_file)

    fam = np.array([family_of(n) for n in names])
    order = sorted(set(fam))
    Fo = np.column_stack([Xo[:, fam == f].mean(1) for f in order])
    Ft = np.column_stack([Xt[:, fam == f].mean(1) for f in order])
    print(f"[info] {len(names)} members -> {len(order)} families", flush=True)
    for f in order:
        j = order.index(f)
        print(f"   {f:14s} n={int((fam == f).sum()):3d}  family-mean AUC="
              f"{roc_auc_score(y, Fo[:, j]):.6f}")
    if args.keep_members:
        Fo = np.hstack([Fo, Xo])
        Ft = np.hstack([Ft, Xt])
        order = order + list(names)

    mu, sd = Fo.mean(0), Fo.std(0) + 1e-9
    Zo, Zt = (Fo - mu) / sd, (Ft - mu) / sd

    nested, nested_scores = [], np.zeros(len(y))
    for k in sorted(np.unique(folds)):
        tr_m, te_m = folds != k, folds == k
        clf = LogisticRegression(C=args.C, max_iter=args.max_iter, tol=args.tol).fit(Zo[tr_m], y[tr_m])
        s = clf.decision_function(Zo[te_m])
        nested_scores[te_m] = s
        nested.append(roc_auc_score(y[te_m], s))
    nested_auc = float(np.mean(nested))
    print(f"[result] NESTED family-mean stack AUC = {nested_auc:.6f} "
          f"folds={[round(v, 6) for v in nested]}", flush=True)

    clf = LogisticRegression(C=args.C, max_iter=args.max_iter, tol=args.tol).fit(Zo, y)
    in_sample = float(roc_auc_score(y, clf.decision_function(Zo)))
    w = pd.Series(clf.coef_[0], index=order)
    print(w.reindex(w.abs().sort_values(ascending=False).index).head(15).to_string())

    test_score = clf.decision_function(Zt)
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(test_score) / len(test_score)}) \
        .to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"stacklr_{args.out}.json").write_text(json.dumps(
        dict(members=list(order), nested_auc=nested_auc, in_sample=in_sample,
             nested_folds=[float(v) for v in nested], weights=w.to_dict()),
        indent=2, default=str))
    print(f"[info] wrote submissions/{args.out}.csv (C={args.C})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
