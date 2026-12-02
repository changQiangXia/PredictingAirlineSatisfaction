#!/usr/bin/env python3
"""Rank-space blend of submission files (test side only).

For external/public candidates that ship a submission file but no OOF, so the
``mix2.py`` / ``mixN.py`` pipelines (which need ``oof/<name>_oof.csv``) cannot be
used.  Everything here is computed on the rank scale, which is what the existing
candidate family uses.

    python src/mix_ext.py --files submissions/mix_fnd35.csv pubdl/x/submission.csv \
        --weights 0.5 0.5 --out mix_demo --ref submissions/mix_fnd35.csv

Writes ``submissions/<out>.csv``; ``--ref`` prints the Spearman rho of each input
and of the blend against a reference submission.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "input" / "sample_submission.csv"


def read_sub(path: str | Path) -> pd.Series:
    d = pd.read_csv(path)
    cols = [c for c in d.columns if c != "id"]
    if len(cols) != 1:
        raise SystemExit(f"{path}: expected one score column, got {cols}")
    s = d.set_index("id")[cols[0]].astype(float)
    if not s.index.is_unique:
        raise SystemExit(f"{path}: duplicate ids")
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None)
    args = ap.parse_args()

    order = pd.read_csv(SAMPLE, usecols=["id"])["id"]
    parts, names = [], []
    for f in args.files:
        s = read_sub(f).reindex(order)
        if s.isna().any():
            raise SystemExit(f"{f}: {int(s.isna().sum())} ids missing vs sample_submission")
        parts.append(rankdata(s.to_numpy()) / len(s))
        names.append(Path(f).stem)

    w = np.array(args.weights, float) if args.weights else np.ones(len(parts))
    if len(w) != len(parts):
        raise SystemExit("--weights must match --files in length")
    w = w / w.sum()
    blend = np.sum([wi * p for wi, p in zip(w, parts)], axis=0)
    blend = rankdata(blend) / len(blend)

    out = ROOT / "submissions" / f"{args.out}.csv"
    pd.DataFrame({"id": order, "satisfaction": blend}).to_csv(out, index=False)
    print(f"[write] {out}")
    print("[weights] " + ", ".join(f"{n}={wi:.3f}" for n, wi in zip(names, w)))

    if args.ref:
        ref = read_sub(args.ref).reindex(order).to_numpy()
        for n, p in zip(names, parts):
            print(f"[rho] {n:<44s} {spearmanr(ref, p).statistic:.6f}")
        print(f"[rho] {'BLEND':<44s} {spearmanr(ref, blend).statistic:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
