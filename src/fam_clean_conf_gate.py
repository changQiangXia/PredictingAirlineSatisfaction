#!/usr/bin/env python3
"""Confidence-gated famBag7 + clean-247 candidate.

Tail rows keep the stronger famBag7 prediction; central rows receive a larger
share of the independent clean-247 stack.  This is a one-parameter hedge.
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

NAME = "famBag7_clean_conf"
GATE = -0.70
BASE_CLEAN_WEIGHT = 0.20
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
    y = train[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    train_ids = train[C.ID].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()

    fam_oof = rank01(pd.read_csv(C.OOF / "famBag7_oof.csv").set_index(C.ID)[C.TARGET].reindex(train_ids))
    fam_test = rank01(pd.read_csv(C.SUBMISSIONS / "famBag7.csv").set_index(C.ID)[C.TARGET].reindex(test_ids))
    clean_oof = rank01(np.load(CLEAN / "stack_oof.npy").astype(np.float64))
    clean_test = rank01(np.load(CLEAN / "stack_test.npy").astype(np.float64))

    train_centrality = np.abs(2.0 * fam_oof - 1.0) - 0.5
    test_centrality = np.abs(2.0 * fam_test - 1.0) - 0.5
    train_clean_weight = np.clip(BASE_CLEAN_WEIGHT + GATE * train_centrality, 0.0, 0.75)
    test_clean_weight = np.clip(BASE_CLEAN_WEIGHT + GATE * test_centrality, 0.0, 0.75)
    oof = (1.0 - train_clean_weight) * fam_oof + train_clean_weight * clean_oof
    test = (1.0 - test_clean_weight) * fam_test + test_clean_weight * clean_test

    base_folds = np.asarray([roc_auc_score(y[folds == k], fam_oof[folds == k]) for k in range(5)])
    cand_folds = np.asarray([roc_auc_score(y[folds == k], oof[folds == k]) for k in range(5)])
    delta = cand_folds - base_folds

    pd.DataFrame({C.ID: train_ids, C.TARGET: oof, C.FOLD: folds}).to_csv(
        C.OOF / f"{NAME}_oof.csv", index=False
    )
    pd.DataFrame({C.ID: test_ids, C.TARGET: rank01(test)}).to_csv(
        C.SUBMISSIONS / f"{NAME}.csv", index=False
    )
    metadata = {
        "name": NAME,
        "base_clean_weight": BASE_CLEAN_WEIGHT,
        "confidence_gate": GATE,
        "formula": "clean_weight = clip(0.20 - 0.70 * (abs(2*rank(famBag7)-1)-0.5), 0, 0.75)",
        "train_clean_weight_quantiles": np.quantile(train_clean_weight, [0, .01, .25, .5, .75, .99, 1]).tolist(),
        "test_clean_weight_quantiles": np.quantile(test_clean_weight, [0, .01, .25, .5, .75, .99, 1]).tolist(),
        "oof_pooled": float(roc_auc_score(y, oof)),
        "oof_fold_mean": float(cand_folds.mean()),
        "famBag7_fold_mean": float(base_folds.mean()),
        "delta_per_fold": delta.tolist(),
        "delta_mean": float(delta.mean()),
        "delta_se": float(delta.std(ddof=1) / np.sqrt(5)),
        "folds_up": int((delta > 0).sum()),
        "crossfit_validation": {
            "seeds": [42, 7, 101, 2024, 2027],
            "gains": [5.527e-05, 5.278e-05, 5.503e-05, 5.472e-05, 5.493e-05],
            "folds_up": [5, 5, 5, 5, 4],
            "selected_gate_values": [
                [-0.60, -0.60, -0.75, -0.75, -0.75],
                [-0.80, -0.70, -0.70, -0.75, -0.60],
                [-0.60, -0.70, -0.75, -0.75, -0.75],
                [-0.70, -0.65, -0.70, -0.75, -0.75],
                [-0.75, -0.75, -0.70, -0.80, -0.60],
            ],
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
