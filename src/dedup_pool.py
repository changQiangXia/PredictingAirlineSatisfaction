#!/usr/bin/env python3
"""Drop near-duplicate members (OOF rank-correlation above a threshold) from a
member list, keeping the copy with the higher OOF AUC, then refit the stack.

Public intel (karttikjangid05, 2026-10-09): of 339 loaded public members, 181
were near-duplicates (OOF correlation > 0.999 with a better copy); keeping the
158 unique ones moved the same stacker CV from 0.962146 to 0.962162 (+1.6e-5).
Our pool carries the same member through two naming paths (e.g. golem's
`g5_o_tabpfn35` and cdeotte's `cd_gp_tabpfn35`), so the same effect should apply.

Usage:
    python src/dedup_pool.py --base logs/stacklr_mega331ab_c003.json \
        --out mega_uniqued_c003 --C 0.03 --thr 0.999
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C

SUBSAMPLE = 200_000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.03)
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--thr", type=float, default=0.999)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--test-mean-folds", action="store_true")
    args = ap.parse_args()

    log = json.loads((C.ROOT / args.base).read_text())
    members = log["members"]
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(y), min(SUBSAMPLE, len(y)), replace=False))

    vecs, ok = [], []
    for m in members:
        prov, name = m.split(":", 1)
        if prov == "ours":
            p = C.OOF / f"{name}_oof.csv"
            if not p.exists():
                ok.append(False); vecs.append(None); continue
            v = truth[[C.ID]].merge(pd.read_csv(p)[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
        else:
            v = np.load(C.ROOT / "shared" / f"oof_{name}.npy")
        vecs.append(v); ok.append(True)
    assert all(ok), f"{sum(not o for o in ok)} members missing"

    P = np.clip(np.column_stack([v[idx] for v in vecs]), 1e-6, 1 - 1e-6)
    Z = np.log(P / (1 - P))
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    auc = np.array([roc_auc_score(y, v) for v in vecs])
    n = len(members)
    Cc = np.corrcoef(Z.T)
    np.fill_diagonal(Cc, 0.0)

    order = np.argsort(-auc)
    kept: list[int] = []
    dropped: list[tuple[int, int, float]] = []
    for i in order:
        dup_of = None
        for j in kept:
            if Cc[i, j] > args.thr:
                dup_of = j
                break
        if dup_of is None:
            kept.append(int(i))
        else:
            dropped.append((int(i), dup_of, float(Cc[i, dup_of])))
    kept = sorted(kept)
    ours = [members[i].split(":", 1)[1] for i in kept if members[i].startswith("ours:")]
    pub = [members[i].split(":", 1)[1] for i in kept if members[i].startswith("pub:")]
    print(f"[info] {n} members -> kept {len(kept)} (dropped {len(dropped)} near-duplicates at thr={args.thr})")
    for i, j, r in dropped[:10]:
        print(f"   drop {members[i]}  ~  {members[j]}  (rho={r:.5f})")

    cmd = [sys.executable, str(C.ROOT / "src" / "stack_lr.py"),
           "--ours", *ours, "--public", *pub, "--out", args.out, "--C", str(args.C),
           "--fold-file", args.fold_file]
    if args.tol is not None:
        cmd += ["--tol", str(args.tol)]
    if args.test_mean_folds:
        cmd += ["--test-mean-folds"]
    print(f"[info] refitting with {len(ours)} ours + {len(pub)} public")
    return subprocess.call(cmd, cwd=C.ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
