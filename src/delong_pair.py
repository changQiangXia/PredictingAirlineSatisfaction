#!/usr/bin/env python3
"""Paired DeLong test between two OOF prediction vectors (public advice #750480).

    python src/delong_pair.py --a oof/mix_s31_25_oof.csv --b newpub/atlas23/own_cv_stack_181_oof.npy

Reports AUC, the paired difference, its standard error, z and the implied
public-LB noise (variance scaled 60k/700k) so a private-seat choice can be made
on evidence instead of the rounded public board.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def placements(scores: np.ndarray, y: np.ndarray):
    pos = scores[y == 1]
    neg = np.sort(scores[y == 0])
    # fraction of negatives below each positive (ties count half)
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    v10 = (lo + 0.5 * (hi - lo)) / len(neg)
    # fraction of positives above each negative
    pos_sorted = np.sort(pos)
    lo2 = np.searchsorted(pos_sorted, scores[y == 0], side="right")
    v01 = 1.0 - lo2 / len(pos)
    return v10, v01


def load(path, ids: pd.Series) -> np.ndarray:
    path = str(path)
    if path.endswith(".npy"):
        return np.load(path).astype(float)
    d = pd.read_csv(path)
    col = [c for c in d.columns if c not in ("id", "fold")][0]
    return d.set_index("id")[col].reindex(ids).to_numpy(float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    args = ap.parse_args()
    tr = pd.read_csv(C.INPUT / "train.csv", usecols=["id", C.TARGET])
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    a, b = load(C.ROOT / args.a, tr["id"]), load(C.ROOT / args.b, tr["id"]) if not args.b.startswith("/") else np.load(args.b)
    auc_a, auc_b = roc_auc_score(y, a), roc_auc_score(y, b)
    a10, a01 = placements(a, y)
    b10, b01 = placements(b, y)
    npos, nneg = int(y.sum()), int((1 - y).sum())
    var_a = a10.var(ddof=1) / npos + a01.var(ddof=1) / nneg
    var_b = b10.var(ddof=1) / npos + b01.var(ddof=1) / nneg
    cov = np.cov(a10, b10, ddof=1)[0, 1] / npos + np.cov(a01, b01, ddof=1)[0, 1] / nneg
    diff = auc_b - auc_a
    se = float(np.sqrt(max(var_a + var_b - 2 * cov, 1e-30)))
    print(f"[auc] A {auc_a:.6f} | B {auc_b:.6f} | B-A {diff:+.6f}")
    print(f"[delong] paired SE {se:.6f} | z {diff/se:+.2f} | public-scaled SE {se*np.sqrt(60_000/len(y)):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
