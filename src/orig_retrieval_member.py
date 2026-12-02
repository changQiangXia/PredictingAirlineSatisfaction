#!/usr/bin/env python3
"""Nearest-original-neighbour predictions for synthetic competition rows.

The public original survey dataset is used as a labelled retrieval bank.
Query scores are distance-weighted means of the nearest original labels.  The
bank never contains synthetic labels, so this OOF vector does not depend on the
competition fold assignment.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import s6e10_common as C

ORIG_TARGET_MAP = {"satisfied": 1, "neutral or dissatisfied": 0}
CONTINUOUS = [
    "age",
    "flight_distance",
    "departure_delay_in_minutes",
    "arrival_delay_in_minutes",
]


def load_original() -> tuple[pd.DataFrame, np.ndarray]:
    frames = []
    targets = []
    for filename in ("train.csv", "test.csv"):
        raw = pd.read_csv(C.ROOT / "external" / "original" / filename)
        raw = raw.drop(
            columns=[c for c in raw.columns if str(c).startswith("Unnamed")],
            errors="ignore",
        )
        raw.columns = [C.slug(c) for c in raw.columns]
        targets.append(
            raw.pop(C.TARGET).map(ORIG_TARGET_MAP).to_numpy(np.int8)
        )
        frames.append(
            raw.drop(columns=[C.ID, "inflight_service"], errors="ignore")
        )
    return pd.concat(frames, ignore_index=True), np.concatenate(targets)


def design(
    synthetic: pd.DataFrame,
    original: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    numeric = [
        column
        for column in synthetic.columns
        if column not in (C.ID, C.TARGET, *C.RAW_CATS)
    ]
    numeric = [column for column in numeric if column in synthetic.columns]
    orig_num = original[numeric].copy()
    syn_num = synthetic[numeric].copy()
    med = orig_num.median()
    for frame in (orig_num, syn_num):
        frame.fillna(med, inplace=True)
    scaler = StandardScaler().fit(orig_num)
    orig_parts = [scaler.transform(orig_num).astype(np.float32)]
    syn_parts = [scaler.transform(syn_num).astype(np.float32)]
    for column in C.RAW_CATS:
        categories = sorted(
            set(original[column].astype(str))
            | set(synthetic[column].astype(str))
        )
        mapping = {value: i for i, value in enumerate(categories)}
        orig_parts.append(
            np.eye(len(categories), dtype=np.float32)[
                original[column].astype(str).map(mapping).to_numpy()
            ]
        )
        syn_parts.append(
            np.eye(len(categories), dtype=np.float32)[
                synthetic[column].astype(str).map(mapping).to_numpy()
            ]
        )
    return np.hstack(orig_parts), np.hstack(syn_parts)


def query(
    index: faiss.Index,
    values: np.ndarray,
    bank_labels: np.ndarray,
    k: int,
    chunk_size: int,
) -> dict[str, np.ndarray]:
    predictions = {
        "k5": np.empty(len(values), dtype=np.float64),
        "k10": np.empty(len(values), dtype=np.float64),
        "k25": np.empty(len(values), dtype=np.float64),
    }
    started = time.time()
    for start in range(0, len(values), chunk_size):
        stop = min(start + chunk_size, len(values))
        distances, indices = index.search(values[start:stop], k)
        labels = bank_labels[indices]
        weights = 1.0 / (distances + 0.05)
        for top in (5, 10, 25):
            predictions[f"k{top}"][start:stop] = (
                (labels[:, :top] * weights[:, :top]).sum(axis=1)
                / weights[:, :top].sum(axis=1)
            )
        if start == 0 or stop == len(values) or (start // chunk_size) % 5 == 0:
            print(
                f"[retrieval] {stop:,}/{len(values):,} "
                f"elapsed={(time.time()-started)/60:.1f}m",
                flush=True,
            )
    return predictions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="orig_retrieval")
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--chunk-size", type=int, default=20000)
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef-search", type=int, default=128)
    args = ap.parse_args()

    train, test = C.load_raw()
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
    original, y_original = load_original()
    x_original, x_train = design(train, original)
    _, xtest = design(test, original)
    print(
        f"[info] retrieval bank={x_original.shape}, "
        f"train={x_train.shape}, test={xtest.shape}",
        flush=True,
    )

    index = faiss.IndexHNSWFlat(x_original.shape[1], args.m)
    index.hnsw.efConstruction = args.ef_construction
    index.hnsw.efSearch = args.ef_search
    index.add(x_original)
    print("[info] HNSW index built", flush=True)

    train_scores = query(
        index, x_train, y_original, args.k, args.chunk_size
    )
    test_scores = query(index, xtest, y_original, args.k, args.chunk_size)
    report = {}
    for suffix in train_scores:
        train_score = train_scores[suffix]
        test_score = test_scores[suffix]
        auc = roc_auc_score(y, train_score)
        fold_auc = np.mean(
            [
                roc_auc_score(
                    y[folds == fold], train_score[folds == fold]
                )
                for fold in sorted(np.unique(folds))
            ]
        )
        report[suffix] = {
            "pooled_auc": float(auc),
            "fold_mean_auc": float(fold_auc),
        }
        pd.DataFrame(
            {C.ID: train[C.ID], C.TARGET: train_score, C.FOLD: folds}
        ).to_csv(C.OOF / f"{args.name}_{suffix}_oof.csv", index=False)
        pd.DataFrame(
            {C.ID: test[C.ID], C.TARGET: test_score}
        ).to_csv(C.SUBMISSIONS / f"{args.name}_{suffix}.csv", index=False)
        print(
            f"[{suffix}] pooled={auc:.7f}, fold-mean={fold_auc:.7f}",
            flush=True,
        )
    (C.LOGS / f"{args.name}.json").write_text(
        json.dumps(
            {
                "name": args.name,
                "k": args.k,
                "hnsw_m": args.m,
                "ef_construction": args.ef_construction,
                "ef_search": args.ef_search,
                "scores": report,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
