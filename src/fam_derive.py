#!/usr/bin/env python3
"""Derived "super-families": rank-average the members of one recipe group.

Motivation: the pool holds the same recipe under several fold partitions
(_f42/_f777/_f2024) and model seeds (_s17/...).  Each is honest, and their
errors decorrelate a little, so the rank-average of a group is usually a
slightly stronger *and* lower-variance candidate than any single member --
exactly what the greedy soup selection wants.  Derived families are written as
`poolNN_dv_<recipe>` so `fam_bag.py` picks them up automatically.

    python src/fam_derive.py --gate 0.96250
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def r01(v: np.ndarray) -> np.ndarray:
    return rankdata(v) / len(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=float, default=0.96250)
    ap.add_argument("--min-group", type=int, default=2)
    ap.add_argument("--prefix", default="poolNN_dv_")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    def fn(v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v, dtype=float)
        for k in np.unique(folds):
            m = folds == k
            out[m] = r01(v[m])
        return out

    def loof(n: str) -> np.ndarray:
        d = pd.read_csv(C.OOF / f"{n}_oof.csv")
        return truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()

    def tst(n: str) -> np.ndarray:
        s = pd.read_csv(C.SUBMISSIONS / f"{n}.csv")
        if "id" in s.columns:
            s = pd.DataFrame({"id": test_ids}).merge(s[["id", "satisfaction"]], on="id", how="left")
        return r01(s["satisfaction"].to_numpy())

    def foldmean(o: np.ndarray) -> float:
        return float(np.mean([roc_auc_score(y[folds == k], o[folds == k]) for k in range(5)]))

    groups: dict[str, list[str]] = defaultdict(list)
    auc: dict[str, float] = {}
    for p in sorted(glob.glob(str(C.OOF / "poolNN*_oof.csv"))):
        n = os.path.basename(p).replace("_oof.csv", "")
        if "boost" in n.lower() or n.startswith(args.prefix):
            continue
        if not (C.SUBMISSIONS / f"{n}.csv").exists():
            continue
        v = np.nan_to_num(loof(n), nan=0.5)
        a = foldmean(v)
        if a < args.gate:
            continue
        key = re.sub(r"(_f\d+|_s\d+)$", "", n)
        groups[key].append(n)
        auc[n] = a

    made = []
    for key, members in sorted(groups.items()):
        if len(members) < args.min_group:
            continue
        name = f"{args.prefix}{key.replace('poolNN_', '').replace('poolNN', '')}"
        if name in auc and name.startswith(args.prefix):
            # already derived from a previous run: rebuild anyway (cheap, deterministic)
            pass
        o = fn(np.mean([fn(np.nan_to_num(loof(m), nan=0.5)) for m in members], axis=0))
        t = r01(np.mean([tst(m) for m in members], axis=0))
        a = foldmean(o)
        print(f"[group] {name}: {len(members)} members -> OOF {a:.7f} "
              f"(best member {max(auc[m] for m in members):.7f})", flush=True)
        print(f"        members: {members}", flush=True)
        if not args.dry:
            pd.DataFrame({"id": truth["id"], "satisfaction": o, "fold": folds}).to_csv(
                C.OOF / f"{name}_oof.csv", index=False)
            pd.DataFrame({"id": test_ids, "satisfaction": t}).to_csv(
                C.SUBMISSIONS / f"{name}.csv", index=False)
            (C.LOGS / f"{name}.json").write_text(json.dumps(
                dict(name=name, derived_from=members, oof=a), indent=2))
        made.append((a, name, members))

    if made:
        best = max(made)
        print(f"\n[best derived] {best[1]} OOF {best[0]:.7f}")
    print(f"[total] {len(made)} derived families written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
