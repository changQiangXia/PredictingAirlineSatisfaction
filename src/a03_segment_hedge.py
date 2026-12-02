#!/usr/bin/env python3
"""Inject the own hedge only in stable passenger segments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import s6e10_common as C


def rank01(v: np.ndarray) -> np.ndarray:
    return rankdata(np.asarray(v, dtype=np.float64)) / len(v)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--weight", type=float, default=0.01)
    ap.add_argument("--hedge", default="fam_clean_negstu_seedavg5.csv")
    args = ap.parse_args()

    train = pd.read_csv(C.INPUT / "train.csv")
    test = pd.read_csv(C.INPUT / "test.csv")
    train.columns = [C.slug(c) for c in train.columns]
    test.columns = [C.slug(c) for c in test.columns]
    segments = [
        "business|business travel|loyal customer",
        "eco|personal travel|loyal customer",
    ]

    def segment(frame: pd.DataFrame) -> np.ndarray:
        return (
            frame["class"].astype(str).str.lower()
            + "|" + frame["type_of_travel"].astype(str).str.lower()
            + "|" + frame["customer_type"].astype(str).str.lower()
        ).to_numpy()

    test_mask = np.isin(segment(test), segments)
    anchor = rank01(pd.read_csv(C.ROOT / "newpub/endgame225/a03_X_dir175.csv")[C.TARGET].to_numpy())
    hedge = rank01(pd.read_csv(C.SUBMISSIONS / args.hedge)[C.TARGET].to_numpy())
    pred = anchor.copy()
    pred[test_mask] = (1.0 - args.weight) * anchor[test_mask] + args.weight * hedge[test_mask]
    pred = rank01(pred)

    out = C.SUBMISSIONS / f"{args.name}.csv"
    pd.DataFrame({C.ID: test[C.ID].to_numpy(), C.TARGET: pred}).to_csv(out, index=False)
    sample = pd.read_csv(C.INPUT / "sample_submission.csv")
    check = pd.read_csv(out)
    assert len(check) == len(sample) == 299844 and check[C.ID].equals(sample[C.ID])
    assert np.isfinite(check[C.TARGET]).all() and check[C.TARGET].between(0, 1).all()

    meta = {
        "name": args.name,
        "hedge": args.hedge,
        "weight": args.weight,
        "segments": segments,
        "test_segment_rows": int(test_mask.sum()),
        "rho_anchor_hedge": float(spearmanr(anchor, hedge).statistic),
        "md5": md5(out),
    }
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
