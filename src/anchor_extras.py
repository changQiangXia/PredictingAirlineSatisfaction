#!/usr/bin/env python3
"""Second-generation anchor search: which pool-level family outputs to append
as stack columns, and at what L2 strength.

`anchor_search.py` found that appending four family outputs (ctx / consensus
pseudo / derived super-family / soup) to the loose stack lifts honest nested CV
by +1.86e-4 (5/5 folds).  This script screens *more* family columns and two C
values with the strict solver settings, then writes the winner as a candidate.

    python src/anchor_extras.py --out best_anchor3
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

FAMILY_COLS = {
    "ctx": "poolNN_ctx100_realm_rankAUC_pseudo_f777",
    "ctx8": "poolNN_ctx8_100_realm_rankAUC_pseudo_f777",
    "ctxr": "poolNN_ctx100_realmlp_rankAUC_pseudo_f777",
    "ctxres": "poolNN_ctx100_resnet_rankAUC_pseudo_f42",
    "pC": "poolNN_g100_realm_rankAUC_pseudoC_f777",
    "dv": "poolNN_dv_top100_realm_rankAUC_pseudo",
    "dvr": "poolNN_dv_top90_realmlp_rankAUC_pseudo",
    "s31": "poolNN_g100_realm_rankAUC_pseudo_f777_s31",
    "soup": "famBag4",
    "soup5": "famBag5",
    "ext_r": "poolNN_ext_top100_realm_rankAUC_pseudo_f777",
    "ext_x": "poolNN_ext_top100_resnet_rankAUC_pseudo_f2024",
}

CONFIGS = [
    ("ex3_C0.03", ["ctx", "pC", "dv"], 0.03),
    ("ex4_C0.03", ["ctx", "pC", "dv", "soup"], 0.03),
    ("ex8_C0.03", ["ctx", "ctx8", "ctxr", "ctxres", "pC", "dv", "dvr", "s31"], 0.03),
    ("ex9_C0.03", ["ctx", "ctx8", "ctxr", "ctxres", "pC", "dv", "dvr", "s31", "soup"], 0.03),
    ("ex4_C0.1", ["ctx", "pC", "dv", "soup"], 0.1),
    ("ex9_C0.1", ["ctx", "ctx8", "ctxr", "ctxres", "pC", "dv", "dvr", "s31", "soup"], 0.1),
    ("ex11_C0.1", ["ctx", "ctx8", "ctxr", "ctxres", "pC", "dv", "dvr", "s31", "soup", "ext_r", "ext_x"], 0.1),
]


def r01(v):
    return rankdata(v) / len(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/stacklr_mega_clean331_c003.json")
    ap.add_argument("--out", default="best_anchor3")
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--only", default=None, help="comma-separated config names to run")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()
    log = json.load(open(C.ROOT / args.log))
    members = log["members"]
    ours = [m.split(":", 1)[1] for m in members if m.startswith("ours:")]
    pub = [m.split(":", 1)[1] for m in members if m.startswith("pub:")]
    names, Xo, Xt, _, _, _ = load_members(ours, pub, space="logit")
    print(f"[info] members={len(names)}", flush=True)

    def col(n):
        d = pd.read_csv(C.OOF / f"{n}_oof.csv")
        v = truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
        v = np.nan_to_num(v, nan=0.5)
        o = np.empty_like(v)
        for f in np.unique(folds):
            m = folds == f
            o[m] = r01(v[m])
        t = pd.read_csv(C.SUBMISSIONS / f"{n}.csv")["satisfaction"].to_numpy()
        return o, r01(t)

    cache = {}

    def extras(keys):
        eo, et = [], []
        for k in keys:
            if k not in cache:
                if not (C.OOF / f"{FAMILY_COLS[k]}_oof.csv").exists():
                    print(f"[skip col] {k} missing", flush=True)
                    continue
                cache[k] = col(FAMILY_COLS[k])
            eo.append(cache[k][0]); et.append(cache[k][1])
        if not eo:
            return None, None
        return np.column_stack(eo), np.column_stack(et)

    def nested(A, B, cval):
        pred = np.zeros(len(y)); aucs = []
        for k in np.unique(folds):
            tr, te = folds != k, folds == k
            clf = LogisticRegression(C=cval, max_iter=args.max_iter, tol=args.tol)
            clf.fit(A[tr], y[tr])
            pred[te] = clf.decision_function(A[te])
            aucs.append(float(roc_auc_score(y[te], pred[te])))
        return float(np.mean(aucs)), aucs, pred

    results, best = {}, (0.0, None, None, None, None)
    only = set(args.only.split(",")) if args.only else None
    for name, keys, cval in CONFIGS:
        if only and name not in only:
            continue
        eo, et = extras(keys)
        if eo is None:
            continue
        A = np.column_stack([Xo, eo]); B = np.column_stack([Xt, et])
        auc, aucs, pred = nested(A, B, cval)
        results[name] = dict(nested=auc, folds=aucs, cols=keys)
        print(f"[config] {name:<12} cols={len(keys)} C={cval} nested {auc:.7f}", flush=True)
        if auc > best[0]:
            best = (auc, name, A, B, cval, pred)

    if best[1]:
        name, A, B, cval, pred = best[1], best[2], best[3], best[4], best[5]
        print(f"[best] {name} nested {best[0]:.7f}", flush=True)
        clf = LogisticRegression(C=cval, max_iter=2000, tol=1e-4)
        clf.fit(A, y)
        pd.DataFrame({"id": test_ids, "satisfaction": r01(clf.decision_function(B))}).to_csv(
            C.SUBMISSIONS / f"{args.out}.csv", index=False)
        pd.DataFrame({"id": truth["id"], "satisfaction": pred, "fold": folds}).to_csv(
            C.OOF / f"{args.out}_oof.csv", index=False)
        (C.LOGS / f"{args.out}.json").write_text(json.dumps(
            dict(name=args.out, config=name, nested=best[0], cols=results[name]["cols"], all=results),
            indent=2))
        print(f"[saved] submissions/{args.out}.csv + oof/{args.out}_oof.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
