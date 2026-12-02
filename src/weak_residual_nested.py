#!/usr/bin/env python3
"""Nested Ridge stacking of weak-model residual directions.

The strong base remains fixed inside each model.  Ridge only predicts the
binary-label residual from a small set of decorrelated weak-model directions.
The Ridge penalty is selected inside each outer training split, so the held-out
fold is never used for either coefficient or alpha selection.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

import s6e10_common as C

WEAK = [
    "a03_tail_s05_w05_seedavg5",
    "a03_tail_cat_s05_w05",
    "a03_tail_realmlp_s05",
    "a03_tail_noise_down05",
    "a03_tail_soft05",
    "a03_student_mid255",
    "xgb_noise_flip_bag5",
    "a03_rank_s10",
]
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def read_oof(name: str, ids: pd.Series) -> np.ndarray:
    frame = pd.read_csv(C.OOF / f"{name}_oof.csv")
    values = frame.set_index(C.ID)[C.TARGET].reindex(ids).to_numpy(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"invalid OOF vector: {name}")
    return values


def rank_per_fold(values: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float64)
    for fold in np.unique(folds):
        mask = folds == fold
        out[mask] = rankdata(values[mask], method="average") / mask.sum()
    return out


def fit_direction(
    y: np.ndarray,
    base: np.ndarray,
    directions: np.ndarray,
    fit: np.ndarray,
    valid: np.ndarray,
    alpha: float,
) -> np.ndarray:
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(directions[fit], y[fit] - base[fit])
    return base[valid] + model.predict(directions[valid])


def main() -> int:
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
    base = rank_per_fold(
        read_oof("famBag7_clean_conf", ids), folds
    )
    b3 = rank_per_fold(read_oof("fam_clean_negstu_t05", ids), folds)
    weak = np.column_stack(
        [
            rank_per_fold(read_oof(name, ids), folds)
            for name in WEAK
        ]
    )
    directions = base[:, None] - weak
    print(
        f"[info] directions={directions.shape}, "
        f"base OOF={roc_auc_score(y, base):.7f}",
        flush=True,
    )

    candidate = np.empty(len(y), dtype=np.float64)
    selected = []
    for outer in sorted(np.unique(folds)):
        fit = folds != outer
        valid = folds == outer
        inner_scores = {}
        for alpha in ALPHAS:
            inner_pred = np.empty(len(y), dtype=np.float64)
            for inner in sorted(np.unique(folds[fit])):
                inner_fit_mask = fit.copy()
                inner_fit_mask[folds == inner] = False
                inner_valid_mask = folds == inner
                inner_pred[inner_valid_mask] = fit_direction(
                    y,
                    base,
                    directions,
                    inner_fit_mask,
                    inner_valid_mask,
                    alpha,
                )
            # Rank within each inner validation fold before pooling so fold
            # calibration cannot select the penalty.
            inner_ranked = inner_pred.copy()
            for inner in sorted(np.unique(folds[fit])):
                inner_valid_mask = folds == inner
                inner_ranked[inner_valid_mask] = rankdata(
                    inner_pred[inner_valid_mask]
                )
            inner_scores[alpha] = roc_auc_score(
                y[fit], inner_ranked[fit]
            )
        alpha = max(inner_scores, key=inner_scores.get)
        pred = fit_direction(
            y, base, directions, fit, valid, alpha
        )
        candidate[valid] = rankdata(pred)
        selected.append(
            {
                "fold": int(outer),
                "alpha": float(alpha),
                "inner_auc": float(inner_scores[alpha]),
                "candidate_auc": float(roc_auc_score(y[valid], pred)),
                "b3_auc": float(roc_auc_score(y[valid], b3[valid])),
                "delta_vs_b3": float(
                    roc_auc_score(y[valid], pred)
                    - roc_auc_score(y[valid], b3[valid])
                ),
                "delta_vs_base": float(
                    roc_auc_score(y[valid], pred)
                    - roc_auc_score(y[valid], base[valid])
                ),
            }
        )
        print(
            f"[fold {outer}] alpha={alpha:g} "
            f"delta_b3={selected[-1]['delta_vs_b3']:+.2e} "
            f"delta_base={selected[-1]['delta_vs_base']:+.2e}",
            flush=True,
        )

    delta = np.array([row["delta_vs_b3"] for row in selected])
    candidate_auc = roc_auc_score(y, candidate)
    report = {
        "weak_members": WEAK,
        "alphas": ALPHAS,
        "candidate_auc": float(candidate_auc),
        "b3_auc": float(roc_auc_score(y, b3)),
        "base_auc": float(roc_auc_score(y, base)),
        "fold_mean_delta_vs_b3": float(delta.mean()),
        "folds_positive_vs_b3": int((delta > 0).sum()),
        "selected": selected,
        "rho_candidate_b3": float(spearmanr(candidate, b3).statistic),
    }
    (C.LOGS / "weak_residual_nested.json").write_text(
        json.dumps(report, indent=2)
    )
    np.save(
        C.ROOT / "preds" / "weak_residual_nested_oof.npy", candidate
    )
    print(json.dumps(report, indent=2))
    return 0 if (delta > 0).sum() >= 4 and delta.mean() >= 5e-6 else 2


if __name__ == "__main__":
    raise SystemExit(main())
