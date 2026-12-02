#!/usr/bin/env python3
"""Merge per-fold tail-student predictions produced by train_tail_student_a03."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--fold-file", default="train_folds7.csv")
    args = ap.parse_args()

    train = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    y = (
        train[C.TARGET]
        .astype(str)
        .str.lower()
        .eq("true")
        .to_numpy(np.int8)
    )
    source_folds = pd.read_csv(
        C.INPUT / args.fold_file, usecols=[C.FOLD]
    )[C.FOLD].to_numpy()
    oof = np.empty(len(train), dtype=np.float64)
    for fold in np.unique(source_folds):
        frame = pd.read_csv(C.OOF / f"{args.name}_f{fold}_oof.csv")
        oof[frame[C.ID].to_numpy()] = frame[C.TARGET].to_numpy()
    if not np.isfinite(oof).all():
        raise ValueError("missing one or more fold OOF files")
    normalized = oof.copy()
    for fold in np.unique(source_folds):
        mask = source_folds == fold
        normalized[mask] = rankdata(oof[mask]) / mask.sum()

    test = np.mean(
        [
            np.load(
                C.ROOT / "preds" / f"{args.name}_f{fold}_test.npy"
            )
            for fold in np.unique(source_folds)
        ],
        axis=0,
    )
    test = rankdata(test) / len(test)
    train_ids = train[C.ID]
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID]
    pd.DataFrame(
        {C.ID: train_ids, C.TARGET: normalized, C.FOLD: source_folds}
    ).to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({C.ID: test_ids, C.TARGET: test}).to_csv(
        C.SUBMISSIONS / f"{args.name}.csv", index=False
    )
    report = {
        "name": args.name,
        "fold_file": args.fold_file,
        "n_folds": int(len(np.unique(source_folds))),
        "pooled_oof_auc": float(roc_auc_score(y, normalized)),
        "fold_mean_oof_auc": float(
            np.mean(
                [
                    roc_auc_score(
                        y[source_folds == fold],
                        normalized[source_folds == fold],
                    )
                    for fold in np.unique(source_folds)
                ]
            )
        ),
    }
    (C.LOGS / f"{args.name}.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
