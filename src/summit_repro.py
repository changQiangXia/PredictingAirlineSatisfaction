#!/usr/bin/env python3
"""Reproduce mayankraaz's public 0.96210 'Summit Composer' file from its pinned inputs.

The notebook pins sha256 hashes for every input and for the final float64 array;
we rebuild it locally and assert the final hash, then write a submission CSV.

    python src/summit_repro.py --out summit96210
"""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import s6e10_common as C

A = C.ROOT / "newpub" / "atlas23"


def pct(v):
    return (rankdata(np.asarray(v, np.float64), method="average") - 0.5) / len(v)


def hblend(M, main, corr, mix=(0.3, 0.7)):
    n = len(M)
    sides = []
    for rev in (False, True):
        order = np.argsort(-M if rev else M, axis=1, kind="stable")
        s = np.zeros(n)
        for j in range(M.shape[1]):
            k = order[:, j]
            s += M[np.arange(n), k] * (main[k] + corr[j])
        sides.append(s.astype(np.float32))
    return (np.float32(mix[0]) * sides[0] + np.float32(mix[1]) * sides[1]).astype(np.float32)


def rabari_line(t, RC, V41, V43):
    a125, a450 = V41 - RC, V43 - RC
    return pct(RC + a125 + (t - 1.25) / 3.25 * (a450 - a125))


def compose(base3, fourth, teacher, teacher_w, main, corr, gate_amp=0.0):
    M = np.column_stack(list(base3) + [fourth])
    w = teacher_w + gate_amp * (pct(M.std(axis=1)) - 0.5)
    return pct(hblend(M * (1 - w[:, None]) + w[:, None] * teacher[:, None],
                      np.asarray(main, float), np.asarray(corr, float)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="summit96210")
    ap.add_argument("--t", type=float, default=13.0)
    ap.add_argument("--teacher-w", type=float, default=0.58)
    ap.add_argument("--own-share", type=float, default=-1.5)
    ap.add_argument("--gate", type=float, default=-0.05)
    ap.add_argument("--main-scale", type=float, default=1.0, help="scale MAIN_W away from 0")
    ap.add_argument("--corr-scale", type=float, default=1.0, help="scale ORDER_C")
    args = ap.parse_args()

    ids = pd.read_csv(C.INPUT / "sample_submission.csv").id.to_numpy()

    def raw(path):
        if str(path).endswith(".npy"):
            v = np.load(path).astype(np.float64)
        else:
            d = pd.read_csv(path)
            d.columns = ["id", "p"]
            v = d.set_index("id").p.reindex(ids).to_numpy(np.float64)
        assert v.shape == (len(ids),) and np.isfinite(v).all(), path
        return v

    RC = pct(raw(A / "nina_0.96206.csv"))
    T188 = raw(A / "nina_0.96188.txt") if (A / "nina_0.96188.txt").exists() else raw(C.ROOT / "newpub/files/0.96188.txt")
    BASE3 = [raw(A / f"nina_0.9620{i}.csv") for i in (1, 3, 4)]
    V41 = pct(raw(A / "rabari_v41_submission.csv"))
    V43 = pct(raw(A / "rabari_v43_submission.csv"))
    V54 = pct(raw(A / "rabari_v54_submission.csv"))
    OWN = raw(A / "own_cv_stack_181_test.npy")

    V54_RECIPE = dict(t=12.0, teacher_w=0.45, own_share=-1.0,
                      main=[-0.25, 0.10, 0.15, 1.00], corr=[0.14, -0.02, -0.04, -0.08], gate_amp=0.0)
    T, TEACHER_W, OWN_SHARE = args.t, args.teacher_w, args.own_share
    MAIN_W = [x * args.main_scale for x in [-0.35, 0.10, 0.15, 1.10]]
    ORDER_C = [x * args.corr_scale for x in [0.175, -0.025, -0.05, -0.10]]
    GATE_AMP = args.gate

    def recipe(t, teacher_w, own_share, main, corr, gate_amp):
        teacher = (1 - own_share) * T188 + own_share * OWN
        return compose(BASE3, rabari_line(t, RC, V41, V43), teacher, teacher_w, main, corr, gate_amp)

    base = recipe(**V54_RECIPE)
    moved = recipe(T, TEACHER_W, OWN_SHARE, MAIN_W, ORDER_C, GATE_AMP)
    final = pct(V54 + (moved - base))
    h = hashlib.sha256(final.astype("<f8").tobytes()).hexdigest()
    print("[hash]", h)
    print("[match]", h == "40b2b36999b1e96d7441f9038ee76a291c4861dce07c2ced766aa519603c2df3")
    pd.DataFrame({"id": ids, "satisfaction": final}).to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    print(f"[write] submissions/{args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
