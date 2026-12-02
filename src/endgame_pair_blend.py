#!/usr/bin/env python3
"""Build and validate a two-endpoint rank blend for endgame probing."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import s6e10_common as C


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_vector(path: Path, ids: np.ndarray) -> np.ndarray:
    if path.suffix == ".npy":
        v = np.load(path).astype(np.float64)
        assert len(v) == len(ids)
        return v
    frame = pd.read_csv(path)
    pred_col = "satisfaction" if "satisfaction" in frame else frame.columns[-1]
    if "id" in frame:
        frame = frame.set_index("id").reindex(ids)
    v = frame[pred_col].to_numpy(np.float64)
    assert len(v) == len(ids)
    return v


def rank01(v: np.ndarray) -> np.ndarray:
    return rankdata(v) / len(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--weight-a", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--b-base", type=float, default=0.5)
    ap.add_argument("--b-confidence", type=float, default=0.0,
                    help="add this times centrality(rank(a)); negative means less b in tails")
    args = ap.parse_args()

    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    a_path, b_path = Path(args.a), Path(args.b)
    a = rank01(read_vector(a_path, test_ids))
    b = rank01(read_vector(b_path, test_ids))
    if args.b_confidence:
        centrality = np.abs(2.0 * a - 1.0) - 0.5
        b_weight = np.clip(args.b_base + args.b_confidence * centrality, 0.0, 1.0)
    else:
        b_weight = np.full(len(a), 1.0 - args.weight_a)
    pred = (1.0 - b_weight) * a + b_weight * b
    pred = rank01(pred)

    out = C.SUBMISSIONS / f"{args.out}.csv"
    pd.DataFrame({C.ID: test_ids, C.TARGET: pred}).to_csv(out, index=False)
    sample = pd.read_csv(C.INPUT / "sample_submission.csv")
    check = pd.read_csv(out)
    assert list(check.columns) == list(sample.columns)
    assert len(check) == len(sample) == 299844
    assert check[C.ID].is_unique and check[C.ID].equals(sample[C.ID])
    assert np.isfinite(check[C.TARGET]).all() and check[C.TARGET].between(0, 1).all()

    meta = {
        "name": args.out,
        "a": str(a_path),
        "b": str(b_path),
        "a_md5": md5(a_path),
        "b_md5": md5(b_path),
        "weight_a": args.weight_a,
        "b_base": args.b_base if args.b_confidence else 1.0 - args.weight_a,
        "b_confidence": args.b_confidence,
        "rho_a_b": float(spearmanr(a, b).statistic),
        "output_md5": md5(out),
        "output_rows": int(len(check)),
        "b_weight_quantiles": np.quantile(b_weight, [0, .01, .25, .5, .75, .99, 1]).tolist(),
    }
    (C.LOGS / f"{args.out}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
