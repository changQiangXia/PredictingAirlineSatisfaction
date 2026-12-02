#!/usr/bin/env python3
"""One-shot pre-submission audit for candidate submissions.

    python src/verify_candidate.py --names famBag3_rerun mix_soup50b mix_soup25b

For every candidate it reports: guard verdict (via src/guard_submission.py),
md5, file-level fold-mean OOF, rho against the LB-verified anchor
(`d25_poolNN25`) and against `famBag3_rerun`, and — when the candidate was
produced by fam_bag.py — the per-fold blind-bag numbers plus a check that no
'boost' (leaky) family entered any bag.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--anchor", default="d25_poolNN25")
    ap.add_argument("--ref", default="famBag3_rerun")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()

    def loof(n):
        d = pd.read_csv(C.OOF / f"{n}_oof.csv")
        return np.nan_to_num(truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")
                             ["satisfaction"].to_numpy(), nan=0.5)

    def tst_rank(n):
        v = pd.read_csv(C.SUBMISSIONS / f"{n}.csv")["satisfaction"].to_numpy()
        return rankdata(v) / len(v)

    ref = {n: tst_rank(n) for n in (args.anchor, args.ref) if (C.SUBMISSIONS / f"{n}.csv").exists()}
    rc_all = 0
    for n in args.names:
        path = C.SUBMISSIONS / f"{n}.csv"
        print(f"\n=== {n}")
        if not path.exists():
            print("  MISSING submission file"); rc_all = 1; continue
        g = subprocess.run([sys.executable, "src/guard_submission.py", "--submission", str(path),
                            "--sample", "input/sample_submission.csv"], capture_output=True, text=True)
        verdict = [ln for ln in g.stdout.splitlines() if ln.startswith("[result]")]
        print(f"  guard: {verdict[0] if verdict else g.stdout.strip()[-80:]}")
        print(f"  md5:   {md5(path)}")
        if (C.OOF / f"{n}_oof.csv").exists():
            o = loof(n)
            a = float(np.mean([roc_auc_score(y[folds == k], o[folds == k]) for k in range(5)]))
            print(f"  file-level fold-mean OOF: {a:.7f}")
            for rn, rv in ref.items():
                if rn != n:
                    print(f"  rho(test) vs {rn}: {np.corrcoef(tst_rank(n), rv)[0,1]:.5f}")
        jp = C.LOGS / f"{n}.json"
        if jp.exists():
            d = json.load(open(jp))
            if "bags" in d:
                bad = [i for i, b in enumerate(d["bags"]) if any("boost" in x.lower() for x in b)]
                sizes = [len(b) for b in d["bags"]]
                print(f"  bags: {len(d['bags'])} (sizes {sizes}); leaky bags: {bad or 'none'}")
                uniq = sorted({x for b in d["bags"] for x in b})
                print(f"  families used across bags: {len(uniq)} unique")
            if "oof" in d:
                print(f"  logged OOF: {d['oof']:.7f}")
    return rc_all


if __name__ == "__main__":
    raise SystemExit(main())
