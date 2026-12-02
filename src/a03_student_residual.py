#!/usr/bin/env python3
"""Apply a tiny student residual to a03 only in high-disagreement rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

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
    ap.add_argument("--strength", type=float, default=0.002)
    ap.add_argument("--quantile", type=float, default=0.80)
    args = ap.parse_args()

    train = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    anchor = rank01(pd.read_csv(C.ROOT / "newpub/endgame225/a03_X_dir175.csv")[C.TARGET].to_numpy())
    student = rank01(pd.read_csv(C.SUBMISSIONS / "a03_tail_s05_w05_seedavg5.csv")[C.TARGET].to_numpy())

    train_b1 = rank01(pd.read_csv(C.OOF / "famBag7_clean_conf_oof.csv").set_index(C.ID)[C.TARGET].reindex(train[C.ID]).to_numpy())
    train_student = rank01(pd.read_csv(C.OOF / "a03_tail_s05_w05_seedavg5_oof.csv").set_index(C.ID)[C.TARGET].reindex(train[C.ID]).to_numpy())
    train_dis = np.abs(train_b1 - train_student)
    test_dis = np.abs(anchor - student)
    threshold = float(np.quantile(train_dis, args.quantile))
    mask = test_dis >= threshold
    pred = anchor.copy()
    pred[mask] += args.strength * (anchor[mask] - student[mask])
    pred = rank01(pred)

    out = C.SUBMISSIONS / f"{args.name}.csv"
    pd.DataFrame({C.ID: test_ids, C.TARGET: pred}).to_csv(out, index=False)
    sample = pd.read_csv(C.INPUT / "sample_submission.csv")
    check = pd.read_csv(out)
    assert len(check) == len(sample) == 299844 and check[C.ID].equals(sample[C.ID])
    assert np.isfinite(check[C.TARGET]).all() and check[C.TARGET].between(0, 1).all()
    meta = {
        "name": args.name,
        "strength": args.strength,
        "disagreement_quantile": args.quantile,
        "threshold": threshold,
        "changed_rows": int(mask.sum()),
        "md5": md5(out),
    }
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
