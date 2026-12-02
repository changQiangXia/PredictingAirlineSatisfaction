#!/usr/bin/env python3
"""Use the trained negative-correction hedge only in high-disagreement rows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import s6e10_common as C

NAME = "fam_clean_condstu_top40"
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
    train = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    tr_ids = train[C.ID].to_numpy()

    def csv_oof(name: str) -> np.ndarray:
        d = pd.read_csv(C.OOF / f"{name}_oof.csv").set_index(C.ID)
        return rank01(d[C.TARGET].reindex(tr_ids).to_numpy())

    def csv_test(name: str) -> np.ndarray:
        d = pd.read_csv(C.SUBMISSIONS / f"{name}.csv").set_index(C.ID)
        return rank01(d[C.TARGET].reindex(test_ids).to_numpy())

    fam_oof = csv_oof("famBag7")
    clean_oof = rank01(np.load(CLEAN / "stack_oof.npy").astype(np.float64))
    b1_oof = csv_oof("famBag7_clean_conf")
    b3_oof = csv_oof("fam_clean_negstu_t05")
    fam_test = csv_test("famBag7")
    clean_test = rank01(np.load(CLEAN / "stack_test.npy").astype(np.float64))
    b1_test = csv_test("famBag7_clean_conf")
    b3_test = csv_test("fam_clean_negstu_t05")

    train_dis = np.abs(fam_oof - clean_oof)
    test_dis = np.abs(fam_test - clean_test)
    threshold = float(np.quantile(train_dis, 0.60))
    oof = np.where(train_dis >= threshold, b3_oof, b1_oof)
    test = np.where(test_dis >= threshold, b3_test, b1_test)
    test = rank01(test)

    out = C.SUBMISSIONS / f"{NAME}.csv"
    pd.DataFrame({C.ID: test_ids, C.TARGET: test}).to_csv(out, index=False)
    pd.DataFrame({C.ID: tr_ids, C.TARGET: oof, C.FOLD: pd.read_csv(C.INPUT / "train_folds.csv")[C.FOLD]}).to_csv(
        C.OOF / f"{NAME}_oof.csv", index=False
    )
    meta = {
        "name": NAME,
        "source_high_disagreement": "fam_clean_negstu_t05.csv",
        "source_other_rows": "famBag7_clean_conf.csv",
        "train_disagreement_quantile": 0.60,
        "threshold": threshold,
        "test_high_disagreement_rows": int((test_dis >= threshold).sum()),
        "md5": md5(out),
        "rho_b1_b3": float(spearmanr(b1_test, b3_test).statistic),
    }
    (C.LOGS / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
