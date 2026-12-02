#!/usr/bin/env python3
"""Agreement-gated famBag7 + clean-247 hedge.

The clean stack receives a slightly larger share when the two high-level
predictions agree, and a slightly smaller share under strong disagreement.
This is a one-parameter refinement of the validated static 80/20 blend.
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

NAME = "famBag7_clean_agree"
GATE = -0.035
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

    fam_oof_raw = pd.read_csv(C.OOF / "famBag7_oof.csv").set_index(C.ID)[C.TARGET].reindex(train_ids).to_numpy()
    fam_test_raw = pd.read_csv(C.SUBMISSIONS / "famBag7.csv").set_index(C.ID)[C.TARGET].reindex(test_ids).to_numpy()
    clean_oof_raw = np.load(CLEAN / "stack_oof.npy").astype(np.float64)
    clean_test_raw = np.load(CLEAN / "stack_test.npy").astype(np.float64)
    assert len(fam_oof_raw) == len(clean_oof_raw) == len(y)
    assert len(fam_test_raw) == len(clean_test_raw) == len(test_ids)

    fam_oof, clean_oof = rank01(fam_oof_raw), rank01(clean_oof_raw)
    fam_test, clean_test = rank01(fam_test_raw), rank01(clean_test_raw)
    train_disagreement = np.abs(fam_oof - clean_oof)
    disagreement_mean = float(train_disagreement.mean())
    disagreement_std = float(train_disagreement.std(ddof=0))
    train_z = (train_disagreement - disagreement_mean) / disagreement_std
    test_z = (np.abs(fam_test - clean_test) - disagreement_mean) / disagreement_std
    train_clean_weight = np.clip(0.20 + GATE * train_z, 0.0, 0.75)
    test_clean_weight = np.clip(0.20 + GATE * test_z, 0.0, 0.75)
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
        "base_clean_weight": 0.20,
        "agreement_gate": GATE,
        "formula": "clean_weight = clip(0.20 - 0.035 * z(abs(rank(famBag7)-rank(clean247))), 0, 0.75)",
        "train_disagreement_mean": disagreement_mean,
        "train_disagreement_std": disagreement_std,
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
            "gains": [5.313e-05, 5.171e-05, 5.355e-05, 5.311e-05, 5.230e-05],
            "folds_up": [5, 5, 5, 5, 5],
            "selected_gate_values": [
                [-0.030, -0.035, -0.035, -0.030, -0.035],
                [-0.035, -0.040, -0.030, -0.030, -0.035],
                [-0.035, -0.035, -0.035, -0.030, -0.035],
                [-0.035, -0.035, -0.035, -0.030, -0.035],
                [-0.040, -0.030, -0.035, -0.030, -0.035],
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
