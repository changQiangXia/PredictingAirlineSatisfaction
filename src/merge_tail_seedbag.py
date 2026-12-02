#!/usr/bin/env python3
"""Merge per-seed tail-student folds into a rank-averaged OOF/test bag."""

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
    ap.add_argument(
        "--seed-offsets",
        nargs="+",
        type=int,
        default=[42, 142, 242, 342, 442, 542, 642, 742, 842, 942],
    )
    args = ap.parse_args()

    train = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    ids = train[C.ID]
    y = (
        train[C.TARGET]
        .astype(str)
        .str.lower()
        .eq("true")
        .to_numpy(np.int8)
    )
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[
        C.FOLD
    ].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID]

    oof_seed_ranks = []
    test_seed_ranks = []
    seed_meta = []
    for offset in args.seed_offsets:
        stem = (
            "a03_tail_s05_w05"
            if offset == 42
            else f"a03_tail_s05_w05_s{offset}"
        )
        oof = np.empty(len(train), dtype=np.float64)
        for fold in np.unique(folds):
            frame = pd.read_csv(C.OOF / f"{stem}_f{fold}_oof.csv")
            oof[frame[C.ID].to_numpy()] = frame[C.TARGET].to_numpy()
        if not np.isfinite(oof).all():
            raise ValueError(f"missing fold predictions for seed {offset}")
        ranked_oof = np.empty_like(oof)
        for fold in np.unique(folds):
            mask = folds == fold
            ranked_oof[mask] = rankdata(oof[mask]) / mask.sum()
        oof_seed_ranks.append(ranked_oof)

        test = np.mean(
            [
                np.load(C.ROOT / "preds" / f"{stem}_f{fold}_test.npy")
                for fold in np.unique(folds)
            ],
            axis=0,
        )
        ranked_test = rankdata(test) / len(test)
        test_seed_ranks.append(ranked_test)
        auc = float(roc_auc_score(y, oof))
        seed_meta.append(
            {
                "seed_offset": int(offset),
                "oof_auc": auc,
                "test_md5": __import__("hashlib")
                .md5(
                    (
                        C.ROOT / "preds" / f"{stem}_f0_test.npy"
                    ).read_bytes()
                )
                .hexdigest(),
            }
        )
        print(f"[seed {offset}] OOF={auc:.7f}", flush=True)

    merged_oof = np.mean(oof_seed_ranks, axis=0)
    merged_test = np.mean(test_seed_ranks, axis=0)
    merged_test = rankdata(merged_test) / len(merged_test)
    merged_auc = float(roc_auc_score(y, merged_oof))
    fold_auc = np.mean(
        [
            roc_auc_score(y[folds == fold], merged_oof[folds == fold])
            for fold in np.unique(folds)
        ]
    )
    pd.DataFrame(
        {C.ID: ids, C.TARGET: merged_oof, C.FOLD: folds}
    ).to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame(
        {C.ID: test_ids, C.TARGET: merged_test}
    ).to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    report = {
        "name": args.name,
        "n_seeds": len(args.seed_offsets),
        "seed_offsets": args.seed_offsets,
        "pooled_oof_auc": merged_auc,
        "fold_mean_oof_auc": float(fold_auc),
        "seeds": seed_meta,
    }
    (C.LOGS / f"{args.name}.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
