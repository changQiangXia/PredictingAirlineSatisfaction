#!/usr/bin/env python3
"""Inject the OOF-validated own hedge into a03 using its internal disagreement."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import s6e10_common as C

CLEAN = C.ROOT / "pubdl" / "dariushafshar__s6e10-247-public-oofs-one-stack-lb-0-96187"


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
    ap.add_argument("--base", type=float, default=0.02)
    ap.add_argument("--gate", type=float, default=0.01)
    ap.add_argument("--max-weight", type=float, default=0.06)
    ap.add_argument("--hedge", default="famBag7_clean_conf.csv")
    args = ap.parse_args()

    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    anchor = rank01(pd.read_csv(C.ROOT / "newpub/endgame225/a03_X_dir175.csv").iloc[:, -1].to_numpy())
    hedge = rank01(pd.read_csv(C.SUBMISSIONS / args.hedge).iloc[:, -1].to_numpy())
    fam = rank01(pd.read_csv(C.SUBMISSIONS / "famBag7.csv").iloc[:, -1].to_numpy())
    clean = rank01(np.load(CLEAN / "stack_test.npy").astype(np.float64))

    disagreement = np.abs(fam - clean)
    train_fam = rank01(pd.read_csv(C.OOF / "famBag7_oof.csv")[C.TARGET].to_numpy())
    train_clean = rank01(np.load(CLEAN / "stack_oof.npy").astype(np.float64))
    train_disagreement = np.abs(train_fam - train_clean)
    disagreement_mean = float(train_disagreement.mean())
    disagreement_std = float(train_disagreement.std(ddof=0))
    z = (disagreement - disagreement_mean) / disagreement_std
    weight = np.clip(args.base + args.gate * z, 0.0, args.max_weight)
    pred = rank01((1.0 - weight) * anchor + weight * hedge)

    out = C.SUBMISSIONS / f"{args.name}.csv"
    pd.DataFrame({C.ID: test_ids, C.TARGET: pred}).to_csv(out, index=False)
    sample = pd.read_csv(C.INPUT / "sample_submission.csv")
    check = pd.read_csv(out)
    assert list(check.columns) == list(sample.columns)
    assert len(check) == len(sample) == 299844
    assert check[C.ID].is_unique and check[C.ID].equals(sample[C.ID])
    assert np.isfinite(check[C.TARGET]).all() and check[C.TARGET].between(0, 1).all()

    meta = {
        "name": args.name,
        "anchor": "a03_X_dir175.csv",
        "hedge": args.hedge,
        "base_hedge_weight": args.base,
        "disagreement_gate": args.gate,
        "max_hedge_weight": args.max_weight,
        "train_disagreement_mean": disagreement_mean,
        "train_disagreement_std": disagreement_std,
        "test_hedge_weight_quantiles": np.quantile(
            weight, [0, .01, .1, .25, .5, .75, .9, .99, 1]
        ).tolist(),
        "rho_anchor_hedge": float(spearmanr(anchor, hedge).statistic),
        "md5": md5(out),
    }
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
