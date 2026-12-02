#!/usr/bin/env python3
"""Extract one OOF/test member from a packaged member NPZ file."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--member", required=True)
    ap.add_argument("--oof-out", required=True)
    ap.add_argument("--test-out", required=True)
    args = ap.parse_args()

    train = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID]
    with np.load(C.ROOT / args.npz, allow_pickle=False) as data:
        oof = data[f"{args.member}__oof"].astype(np.float64)
        test = data[f"{args.member}__test"].astype(np.float64)
    if len(oof) != len(train) or len(test) != len(test_ids):
        raise ValueError(
            f"length mismatch: oof={len(oof)} train={len(train)} "
            f"test={len(test)} expected_test={len(test_ids)}"
        )
    if not np.isfinite(oof).all() or not np.isfinite(test).all():
        raise ValueError("member contains non-finite predictions")
    pd.DataFrame({C.ID: train[C.ID], C.TARGET: oof}).to_csv(
        C.ROOT / args.oof_out, index=False
    )
    pd.DataFrame({C.ID: test_ids, C.TARGET: test}).to_csv(
        C.ROOT / args.test_out, index=False
    )
    print(
        f"wrote {args.oof_out} and {args.test_out} for {args.member}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
