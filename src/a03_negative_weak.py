#!/usr/bin/env python3
"""Build a negative-weak residual correction for the a03 endgame anchor.

The OOF experiment starts from ``fam_clean_negstu_seedavg5`` and subtracts the
honest nested clean-292 stack:

    corrected = base_rank + c * (base_rank - weak_rank)

The clean-292 OOF is produced by stack_lr's four-folds-fit / one-fold-score
protocol.  ``--group loyal`` restricts the correction to the two large loyal
segments where the paired OOF gain was positive in every fold; this avoids the
small Eco Plus segment where the correction was mixed.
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


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aligned_predictions(path: Path, ids: pd.Series) -> np.ndarray:
    frame = pd.read_csv(path, usecols=[C.ID, C.TARGET])
    if frame[C.ID].duplicated().any():
        raise ValueError(f"duplicate ids in {path}")
    frame = frame.set_index(C.ID).reindex(ids)
    if frame[C.TARGET].isna().any():
        raise ValueError(f"missing ids after alignment in {path}")
    return frame[C.TARGET].to_numpy(np.float64)


def loyal_mask(frame: pd.DataFrame) -> np.ndarray:
    first = (
        frame["class"].astype(str).str.lower().eq("business")
        & frame["type_of_travel"].astype(str).str.lower().eq("business travel")
        & frame["customer_type"].astype(str).str.lower().eq("loyal customer")
    )
    second = (
        frame["class"].astype(str).str.lower().eq("eco")
        & frame["type_of_travel"].astype(str).str.lower().eq("personal travel")
        & frame["customer_type"].astype(str).str.lower().eq("loyal customer")
    )
    return (first | second).to_numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="a03_negstu5_dis01.csv")
    ap.add_argument("--weak", default="mega_clean331_c003.csv")
    ap.add_argument("--student", default=None)
    ap.add_argument("--student-c", type=float, default=0.0)
    ap.add_argument("--c", type=float, default=0.40)
    ap.add_argument("--group", choices=["global", "loyal"], default="loyal")
    ap.add_argument("--oof-base", default=None)
    ap.add_argument("--oof-weak", default=None)
    ap.add_argument("--oof-student", default=None)
    ap.add_argument("--oof-out", default=None)
    ap.add_argument(
        "--fold-normalize-oof",
        action="store_true",
        help="rank each OOF component within its validation fold before combining",
    )
    args = ap.parse_args()

    test = pd.read_csv(C.INPUT / "test.csv")
    test.columns = [C.slug(column) for column in test.columns]
    ids = test[C.ID]

    base = rank01(aligned_predictions(C.SUBMISSIONS / args.base, ids))
    weak = rank01(aligned_predictions(C.SUBMISSIONS / args.weak, ids))
    direction = base - weak

    if args.group == "loyal":
        mask = loyal_mask(test)
    else:
        mask = np.ones(len(test), dtype=bool)

    student = None
    if args.student:
        student = rank01(aligned_predictions(C.SUBMISSIONS / args.student, ids))

    score = base.copy()
    if student is not None:
        score[mask] += args.student_c * (base[mask] - student[mask])
    score[mask] += args.c * direction[mask]
    score = rank01(score)

    out = C.SUBMISSIONS / f"{args.name}.csv"
    pd.DataFrame({C.ID: ids, C.TARGET: score}).to_csv(out, index=False)

    sample = pd.read_csv(C.INPUT / "sample_submission.csv")
    check = pd.read_csv(out)
    assert len(check) == len(sample) == 299_844
    assert check[C.ID].equals(sample[C.ID])
    assert np.isfinite(check[C.TARGET]).all()
    assert check[C.TARGET].between(0, 1).all()

    shifted = np.abs(rank01(base) - rank01(score)) * len(test)
    meta = {
        "name": args.name,
        "base": args.base,
        "weak": args.weak,
        "student": args.student,
        "student_c": args.student_c,
        "c": args.c,
        "group": args.group,
        "affected_rows": int(mask.sum()),
        "rho_base": float(spearmanr(base, score).statistic),
        "mean_abs_rank_shift": float(shifted.mean()),
        "p95_abs_rank_shift": float(np.quantile(shifted, 0.95)),
        "md5": md5(out),
    }

    if args.oof_base or args.oof_weak or args.oof_student or args.oof_out:
        if not (args.oof_base and args.oof_weak and args.oof_out):
            raise ValueError("--oof-base, --oof-weak and --oof-out must be used together")
        if args.student and not args.oof_student:
            raise ValueError("--student requires --oof-student when emitting OOF")
        train = pd.read_csv(C.INPUT / "train.csv")
        train.columns = [C.slug(column) for column in train.columns]
        train_ids = train[C.ID]
        oof_base_frame = pd.read_csv(C.ROOT / args.oof_base, usecols=[C.ID, C.TARGET, C.FOLD])
        oof_folds = oof_base_frame[C.FOLD].to_numpy()

        def norm_oof(path: Path) -> np.ndarray:
            values = aligned_predictions(path, train_ids)
            if not args.fold_normalize_oof:
                return rank01(values)
            result = np.empty(len(values), dtype=np.float64)
            for fold in sorted(np.unique(oof_folds)):
                fold_mask = oof_folds == fold
                result[fold_mask] = rank01(values[fold_mask])
            return result

        oof_base = norm_oof(C.ROOT / args.oof_base)
        oof_weak = norm_oof(C.ROOT / args.oof_weak)
        oof_student = (
            norm_oof(C.ROOT / args.oof_student)
            if args.student
            else None
        )
        oof_mask = loyal_mask(train) if args.group == "loyal" else np.ones(len(train), dtype=bool)
        oof_score = oof_base.copy()
        if oof_student is not None:
            oof_score[oof_mask] += args.student_c * (
                oof_base[oof_mask] - oof_student[oof_mask]
            )
        oof_score[oof_mask] += args.c * (oof_base[oof_mask] - oof_weak[oof_mask])
        oof_score = rank01(oof_score)
        oof_frame = pd.DataFrame({
            C.ID: train_ids,
            C.TARGET: oof_score,
            C.FOLD: oof_folds,
        })
        oof_path = C.ROOT / args.oof_out
        oof_path.parent.mkdir(parents=True, exist_ok=True)
        oof_frame.to_csv(oof_path, index=False)
        y = train[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
        meta["oof_path"] = str(oof_path.relative_to(C.ROOT))
        meta["oof_auc"] = float(roc_auc_score(y, oof_score))
        meta["oof_components_ranked_within_fold"] = bool(args.fold_normalize_oof)

    (C.LOGS / f"{args.name}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
