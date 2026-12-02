#!/usr/bin/env python3
"""Search for a *better anchor* for the 25%-injection recipe.

The public-LB ceiling stuck at 0.96190 for eight different candidates built as
"anchor 75% + new family <= 25%".  That means the only remaining lever is the
anchor itself.  This script rebuilds the loose stack (logit space, no
standardisation, the parent of our d25 anchor) under several configurations and
reports honest nested CV for each:

  * different L2 strengths (C = 0.003 / 0.01 / 0.03 / 0.1)
  * member subsets (all / public-only / top-K by stack weight)
  * rank-space instead of logit space
  * extra columns: our pool-level family outputs (context-gated, consensus
    pseudo, derived super-family, soup) appended as stack inputs

    python src/anchor_search.py --configs all --out best_anchor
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


def r01(v):
    return rankdata(v) / len(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/stacklr_mega_clean331_c003.json")
    ap.add_argument("--out", default="best_anchor")
    ap.add_argument("--configs", default="all")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    log = json.load(open(C.ROOT / args.log))
    members = log["members"]
    ours = [m.split(":", 1)[1] for m in members if m.startswith("ours:")]
    pub = [m.split(":", 1)[1] for m in members if m.startswith("pub:")]
    names, Xo, Xt, y2, folds2, _ = load_members(ours, pub, space="logit")
    assert np.array_equal(y, y2) and np.array_equal(folds, folds2)
    w = pd.Series(log["weights"], index=members)
    print(f"[info] members loaded: {len(names)}", flush=True)

    # optional extra family columns (honest single-family outputs)
    EXTRAS = {
        "ctx": "poolNN_ctx100_realm_rankAUC_pseudo_f777",
        "pC": "poolNN_g100_realm_rankAUC_pseudoC_f777",
        "dv": "poolNN_dv_top100_realm_rankAUC_pseudo",
        "soup": "famBag4",
    }

    def extra_matrix(keys):
        eo, et = [], []
        for k in keys:
            n = EXTRAS[k]
            d = pd.read_csv(C.OOF / f"{n}_oof.csv")
            v = truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
            v = np.nan_to_num(v, nan=0.5)
            o = np.empty_like(v)
            for f in np.unique(folds):
                m = folds == f
                o[m] = r01(v[m])
            s = pd.read_csv(C.SUBMISSIONS / f"{n}.csv")["satisfaction"].to_numpy()
            eo.append(o); et.append(r01(s))
        return np.column_stack(eo), np.column_stack(et)

    def nested(Xo_c, Xt_c, Cval):
        pred = np.zeros(len(y))
        aucs = []
        for k in np.unique(folds):
            tr, te = folds != k, folds == k
            clf = LogisticRegression(C=Cval, max_iter=args.max_iter, tol=args.tol)
            clf.fit(Xo_c[tr], y[tr])
            pred[te] = clf.decision_function(Xo_c[te])
            aucs.append(float(roc_auc_score(y[te], pred[te])))
        return float(np.mean(aucs)), aucs, pred

    configs = {}
    for cval in (0.003, 0.01, 0.03, 0.1):
        configs[f"logit_C{cval}"] = (Xo, Xt, cval)
    pub_idx = [i for i, n in enumerate(names) if n.startswith("pub:")]
    ours_idx = [i for i, n in enumerate(names) if n.startswith("ours:")]
    configs["logit_C0.03_pubonly"] = (Xo[:, pub_idx], Xt[:, pub_idx], 0.03)
    topw = [names.index(n) for n in w.abs().sort_values(ascending=False).index[:150] if n in names]
    configs["logit_C0.03_top150w"] = (Xo[:, topw], Xt[:, topw], 0.03)
    R = np.column_stack([r01(Xo[:, i]) for i in range(Xo.shape[1])])
    Rt = np.column_stack([r01(Xt[:, i]) for i in range(Xt.shape[1])])
    configs["rank_C0.03"] = (R, Rt, 0.03)
    eo, et = extra_matrix(["ctx", "pC", "dv"])
    configs["logit_C0.03_+3fam"] = (np.column_stack([Xo, eo]), np.column_stack([Xt, et]), 0.03)
    eo4, et4 = extra_matrix(list(EXTRAS))
    configs["logit_C0.03_+4fam(soup)"] = (np.column_stack([Xo, eo4]), np.column_stack([Xt, et4]), 0.03)

    wanted = None if args.configs == "all" else set(args.configs.split(","))
    results = {}
    best = (0.0, None)
    for name, (A, B, cval) in configs.items():
        if wanted and name not in wanted:
            continue
        auc, aucs, pred = nested(A, B, cval)
        results[name] = dict(nested=auc, folds=aucs)
        print(f"[config] {name:<26} nested {auc:.7f}  folds+ vs C0.03 "
              f"{sum(1 for a, b in zip(aucs, results.get('logit_C0.03', {}).get('folds', aucs)) if a > b)}/5",
              flush=True)
        if auc > best[0]:
            best = (auc, name, A, B, cval, pred)

    print(f"[best] {best[1]} nested {best[0]:.7f}", flush=True)
    if args.out and best[1]:
        name, A, B, cval, pred = best[1], best[2], best[3], best[4], best[5]
        clf = LogisticRegression(C=cval, max_iter=2000, tol=1e-4)
        clf.fit(A, y)
        raw = clf.decision_function(B)
        pd.DataFrame({"id": test_ids, "satisfaction": r01(raw)}).to_csv(
            C.SUBMISSIONS / f"{args.out}.csv", index=False)
        pd.DataFrame({"id": truth["id"], "satisfaction": pred, "fold": folds}).to_csv(
            C.OOF / f"{args.out}_oof.csv", index=False)
        (C.LOGS / f"{args.out}.json").write_text(json.dumps(
            dict(name=args.out, config=name, nested=best[0], all=results), indent=2))
        print(f"[saved] submissions/{args.out}.csv + oof/{args.out}_oof.csv (config {name})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
