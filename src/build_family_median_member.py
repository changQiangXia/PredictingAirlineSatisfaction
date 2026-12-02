#!/usr/bin/env python3
"""Build a robust family-median OOF/test vector from Xiffly NPZ members."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import s6e10_common as C


def rank_per_fold(values: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float64)
    for fold in np.unique(folds):
        mask = folds == fold
        out[mask] = rankdata(values[mask], method="average") / mask.sum()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--prefix", default="realmlp_")
    ap.add_argument(
        "--regex",
        default=None,
        help="optional regular expression used instead of --prefix",
    )
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    train = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID]
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[
        C.FOLD
    ].to_numpy()
    train_oofs = []
    test_vectors = []
    selected = []
    with np.load(C.ROOT / args.npz, allow_pickle=False) as data:
        names = [str(name) for name in data["members"]]
        for name in names:
            matched = (
                re.search(args.regex, name) is not None
                if args.regex
                else args.prefix in name
            )
            if not matched:
                continue
            oof = data[f"{name}__oof"].astype(np.float64)
            test = data[f"{name}__test"].astype(np.float64)
            if len(oof) != len(train) or len(test) != len(test_ids):
                raise ValueError(f"length mismatch: {name}")
            train_oofs.append(rank_per_fold(oof, folds))
            test_vectors.append(rankdata(test) / len(test))
            selected.append(name)
    if not selected:
        raise ValueError(f"no members matched prefix {args.prefix!r}")

    oof = np.median(np.column_stack(train_oofs), axis=1)
    test = np.median(np.column_stack(test_vectors), axis=1)
    oof = rank_per_fold(oof, folds)
    test = rankdata(test) / len(test)
    oof_path = C.OOF / f"{args.name}_oof.csv"
    test_path = C.SUBMISSIONS / f"{args.name}.csv"
    pd.DataFrame(
        {C.ID: train[C.ID], C.TARGET: oof, C.FOLD: folds}
    ).to_csv(oof_path, index=False)
    pd.DataFrame({C.ID: test_ids, C.TARGET: test}).to_csv(
        test_path, index=False
    )
    report = {
        "name": args.name,
        "prefix": args.prefix,
        "members": selected,
        "n_members": len(selected),
        "oof_path": str(oof_path.relative_to(C.ROOT)),
        "test_path": str(test_path.relative_to(C.ROOT)),
        "test_md5": hashlib.md5(test_path.read_bytes()).hexdigest(),
    }
    (C.LOGS / f"{args.name}.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
