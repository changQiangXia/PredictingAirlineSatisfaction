#!/usr/bin/env python3
"""Inject a bounded orthogonal weak-stack residual into the a03 anchor.

Directly subtracting a correlated weak stack moves too much of the anchor.
This script projects the weak ranking onto the base ranking first, then applies
only the orthogonal residual inside the two large loyal segments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("prediction vector contains non-finite values")
    return rankdata(values, method="average") / len(values)


def aligned(path: Path, ids: pd.Series) -> np.ndarray:
    frame = pd.read_csv(path, usecols=[C.ID, C.TARGET])
    if frame[C.ID].duplicated().any():
        raise ValueError(f"duplicate ids in {path}")
    aligned_values = frame.set_index(C.ID).reindex(ids)[C.TARGET].to_numpy(np.float64)
    if not np.isfinite(aligned_values).all():
        raise ValueError(f"missing ids after alignment in {path}")
    return aligned_values


def loyal_mask(frame: pd.DataFrame) -> np.ndarray:
    business = (
        frame["class"].astype(str).str.lower().eq("business")
        & frame["type_of_travel"].astype(str).str.lower().eq("business travel")
        & frame["customer_type"].astype(str).str.lower().eq("loyal customer")
    )
    eco = (
        frame["class"].astype(str).str.lower().eq("eco")
        & frame["type_of_travel"].astype(str).str.lower().eq("personal travel")
        & frame["customer_type"].astype(str).str.lower().eq("loyal customer")
    )
    return (business | eco).to_numpy()


def projection_residual(base: np.ndarray, weak: np.ndarray) -> tuple[np.ndarray, float]:
    base_centered = base - base.mean()
    weak_centered = weak - weak.mean()
    beta = float(np.dot(base_centered, weak_centered) / np.dot(base_centered, base_centered))
    return weak_centered - beta * base_centered, beta


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="a03_hedge_dis01.csv")
    ap.add_argument("--weak", default="mega_clean331_c003.csv")
    ap.add_argument("--oof-base", default="oof/famBag7_clean_conf_oof.csv")
    ap.add_argument("--oof-weak", default="oof/clean292_member_member_oof.csv")
    ap.add_argument("--strength", type=float, default=-0.625)
    args = ap.parse_args()

    train = pd.read_csv(C.INPUT / "train.csv")
    test = pd.read_csv(C.INPUT / "test.csv")
    train.columns = [C.slug(column) for column in train.columns]
    test.columns = [C.slug(column) for column in test.columns]
    train_ids, test_ids = train[C.ID], test[C.ID]

    oof_frame = pd.read_csv(C.ROOT / args.oof_base, usecols=[C.ID, C.TARGET, C.FOLD])
    folds = oof_frame.set_index(C.ID).reindex(train_ids)[C.FOLD].to_numpy()
    oof_base_raw = aligned(C.ROOT / args.oof_base, train_ids)
    oof_weak_raw = aligned(C.ROOT / args.oof_weak, train_ids)

    oof_base = np.empty(len(train), dtype=np.float64)
    oof_weak = np.empty(len(train), dtype=np.float64)
    oof_residual = np.empty(len(train), dtype=np.float64)
    fold_betas = []
    for fold in sorted(np.unique(folds)):
        mask = folds == fold
        base_rank = rank01(oof_base_raw[mask])
        weak_rank = rank01(oof_weak_raw[mask])
        residual, beta = projection_residual(base_rank, weak_rank)
        oof_base[mask] = base_rank
        oof_weak[mask] = weak_rank
        oof_residual[mask] = residual
        fold_betas.append(beta)

    global_oof_base = rank01(oof_base_raw)
    global_oof_weak = rank01(oof_weak_raw)
    _, projection_beta = projection_residual(global_oof_base, global_oof_weak)

    test_base = rank01(aligned(C.SUBMISSIONS / args.base, test_ids))
    test_weak = rank01(aligned(C.SUBMISSIONS / args.weak, test_ids))
    test_residual, test_beta = projection_residual(test_base, test_weak)

    train_mask = loyal_mask(train)
    test_mask = loyal_mask(test)
    oof_score = oof_base.copy()
    oof_score[train_mask] += args.strength * oof_residual[train_mask]
    oof_score = rank01(oof_score)
    test_score = test_base.copy()
    test_score[test_mask] += args.strength * test_residual[test_mask]
    test_score = rank01(test_score)

    out = C.SUBMISSIONS / f"{args.name}.csv"
    pd.DataFrame({C.ID: test_ids, C.TARGET: test_score}).to_csv(out, index=False)
    oof_out = C.OOF / f"{args.name}_oof.csv"
    pd.DataFrame({C.ID: train_ids, C.TARGET: oof_score, C.FOLD: folds}).to_csv(oof_out, index=False)

    sample = pd.read_csv(C.INPUT / "sample_submission.csv")
    check = pd.read_csv(out)
    assert len(check) == len(sample) == 299_844
    assert check[C.ID].equals(sample[C.ID])
    assert np.isfinite(check[C.TARGET]).all()
    assert check[C.TARGET].between(0, 1).all()

    y = train[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    per_fold = []
    for fold in sorted(np.unique(folds)):
        mask = folds == fold
        per_fold.append({
            "fold": int(fold),
            "base_auc": float(roc_auc_score(y[mask], oof_base[mask])),
            "candidate_auc": float(roc_auc_score(y[mask], oof_score[mask])),
        })
    shifted = np.abs(test_base - test_score) * len(test)
    meta = {
        "name": args.name,
        "base": args.base,
        "weak": args.weak,
        "strength": args.strength,
        "affected_test_rows": int(test_mask.sum()),
        "oof_auc": float(roc_auc_score(y, oof_score)),
        "fold_betas": fold_betas,
        "global_projection_beta": projection_beta,
        "test_projection_beta": test_beta,
        "per_fold": per_fold,
        "rho_base": float(spearmanr(test_base, test_score).statistic),
        "mean_abs_rank_shift": float(shifted.mean()),
        "p95_abs_rank_shift": float(np.quantile(shifted, 0.95)),
        "md5": md5(out),
    }
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
