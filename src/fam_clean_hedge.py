#!/usr/bin/env python3
"""Build an OOF/test-aligned 80/20 famBag7 and clean-247 stack hedge.

This is intentionally a two-member, fixed-dose blend.  The clean-247 member is
the exact OOF/test pair published in Dariush Afshar's public stack, so no
cross-fitted OOF is paired with an unrelated test vector.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C

NAME = "famBag7_clean20"
WEIGHT_FAM = 0.80
CLEAN = C.ROOT / "pubdl" / "dariushafshar__s6e10-247-public-oofs-one-stack-lb-0-96187"


def rank01(v: np.ndarray) -> np.ndarray:
    return rankdata(np.asarray(v, dtype=np.float64)) / len(v)


def fold_scores(y: np.ndarray, folds: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.asarray([roc_auc_score(y[folds == k], pred[folds == k]) for k in range(5)])


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    train = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    y = train[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    train_ids = train[C.ID].to_numpy()

    fam_oof = pd.read_csv(C.OOF / "famBag7_oof.csv").set_index(C.ID)[C.TARGET].reindex(train_ids).to_numpy()
    fam_test = pd.read_csv(C.SUBMISSIONS / "famBag7.csv").set_index(C.ID)[C.TARGET].reindex(test_ids).to_numpy()
    clean_oof = np.load(CLEAN / "stack_oof.npy").astype(np.float64)
    clean_test = np.load(CLEAN / "stack_test.npy").astype(np.float64)
    assert len(fam_oof) == len(clean_oof) == len(y)
    assert len(fam_test) == len(clean_test) == len(test_ids)
    assert np.isfinite(fam_oof).all() and np.isfinite(fam_test).all()
    assert np.isfinite(clean_oof).all() and np.isfinite(clean_test).all()

    fam_oof_r, clean_oof_r = rank01(fam_oof), rank01(clean_oof)
    fam_test_r, clean_test_r = rank01(fam_test), rank01(clean_test)
    oof = WEIGHT_FAM * fam_oof_r + (1.0 - WEIGHT_FAM) * clean_oof_r
    test = WEIGHT_FAM * fam_test_r + (1.0 - WEIGHT_FAM) * clean_test_r

    base_folds = fold_scores(y, folds, fam_oof_r)
    clean_folds = fold_scores(y, folds, clean_oof_r)
    hedge_folds = fold_scores(y, folds, oof)
    delta = hedge_folds - base_folds

    pd.DataFrame({C.ID: train_ids, C.TARGET: oof, C.FOLD: folds}).to_csv(
        C.OOF / f"{NAME}_oof.csv", index=False
    )
    pd.DataFrame({C.ID: test_ids, C.TARGET: rank01(test)}).to_csv(
        C.SUBMISSIONS / f"{NAME}.csv", index=False
    )
    metadata = {
        "name": NAME,
        "weight_famBag7": WEIGHT_FAM,
        "weight_clean247": 1.0 - WEIGHT_FAM,
        "oof_pooled": float(roc_auc_score(y, oof)),
        "oof_fold_mean": float(hedge_folds.mean()),
        "famBag7_fold_mean": float(base_folds.mean()),
        "clean247_fold_mean": float(clean_folds.mean()),
        "delta_per_fold": delta.tolist(),
        "delta_mean": float(delta.mean()),
        "delta_se": float(delta.std(ddof=1) / np.sqrt(5)),
        "folds_up": int((delta > 0).sum()),
        "crossfit_validation": {
            "seeds": [42, 7, 101, 2024, 2027],
            "gains": [3.546377641689968e-05, 3.283615016003161e-05,
                      3.3965017760251295e-05, 3.413424795946085e-05,
                      3.090274040185026e-05],
            "selected_weights": [[0.79, 0.80, 0.81, 0.80, 0.81],
                                 [0.80, 0.82, 0.79, 0.78, 0.81],
                                 [0.81, 0.82, 0.78, 0.79, 0.81],
                                 [0.81, 0.81, 0.80, 0.79, 0.80],
                                 [0.83, 0.79, 0.82, 0.76, 0.80]],
        },
        "inputs": {
            "famBag7_oof_md5": md5(C.OOF / "famBag7_oof.csv"),
            "famBag7_test_md5": md5(C.SUBMISSIONS / "famBag7.csv"),
            "clean247_oof_md5": md5(CLEAN / "stack_oof.npy"),
            "clean247_test_md5": md5(CLEAN / "stack_test.npy"),
        },
    }
    (C.LOGS / f"{NAME}.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
