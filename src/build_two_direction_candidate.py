#!/usr/bin/env python3
"""Build and validate a two-direction rank residual around famBag7."""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def read(path: str, ids: pd.Series) -> np.ndarray:
    frame = pd.read_csv(C.ROOT / path)
    values = frame.set_index(C.ID)[C.TARGET].reindex(ids).to_numpy(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"invalid prediction file: {path}")
    return values


def rank_per_fold(values: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float64)
    for fold in np.unique(folds):
        mask = folds == fold
        out[mask] = rankdata(values[mask]) / mask.sum()
    return out


def rank_global(values: np.ndarray) -> np.ndarray:
    return rankdata(values, method="average") / len(values)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="oof/famBag7_clean_conf_oof.csv")
    ap.add_argument(
        "--base-test", default="submissions/famBag7_clean_conf.csv"
    )
    ap.add_argument(
        "--student", default="oof/a03_tail_s05_w05_seedavg10_oof.csv"
    )
    ap.add_argument(
        "--student-test",
        default="submissions/a03_tail_s05_w05_seedavg10.csv",
    )
    ap.add_argument(
        "--extra", default="oof/xiffly_realmlp_v4fa_s42_oof.csv"
    )
    ap.add_argument(
        "--extra-test",
        default="submissions/xiffly_realmlp_v4fa_s42.csv",
    )
    ap.add_argument("--extra2", default=None)
    ap.add_argument("--extra2-test", default=None)
    ap.add_argument("--a", type=float, default=0.07)
    ap.add_argument("--c", type=float, default=0.09)
    ap.add_argument("--d", type=float, default=0.0)
    ap.add_argument(
        "--reference", default="oof/fam_clean_negstu_t05_oof.csv"
    )
    ap.add_argument(
        "--reference-test", default="submissions/a03_negstu_t05_dis01.csv"
    )
    ap.add_argument(
        "--anchor-test",
        default=None,
        help="optional a03 anchor for direct test-side residual mapping",
    )
    args = ap.parse_args()

    train = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    ids = train[C.ID]
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID]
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

    base_raw = read(args.base, ids)
    student_raw = read(args.student, ids)
    extra_raw = read(args.extra, ids)
    extra2_raw = read(args.extra2, ids) if args.extra2 else None
    reference = rank_per_fold(read(args.reference, ids), folds)
    base = rank_per_fold(base_raw, folds)
    student = rank_per_fold(student_raw, folds)
    extra = rank_per_fold(extra_raw, folds)
    score = base + args.a * (base - student) + args.c * (base - extra)
    if extra2_raw is not None:
        score += args.d * (base - rank_per_fold(extra2_raw, folds))
    score = rank_per_fold(score, folds)

    base_test = rank_global(read(args.base_test, test_ids))
    student_test = rank_global(read(args.student_test, test_ids))
    extra_test = rank_global(read(args.extra_test, test_ids))
    extra2_test = (
        rank_global(read(args.extra2_test, test_ids))
        if args.extra2_test
        else None
    )
    if args.anchor_test:
        anchor_test = rank_global(read(args.anchor_test, test_ids))
        test_score = (
            anchor_test
            + args.a * (base_test - student_test)
            + args.c * (base_test - extra_test)
        )
        if extra2_test is not None:
            test_score += args.d * (base_test - extra2_test)
        test_score = rank_global(test_score)
    else:
        test_score = (
            base_test
            + args.a * (base_test - student_test)
            + args.c * (base_test - extra_test)
        )
        if extra2_test is not None:
            test_score += args.d * (base_test - extra2_test)
        test_score = rank_global(test_score)
    reference_test = read(args.reference_test, test_ids)

    oof_path = C.OOF / f"{args.name}_oof.csv"
    test_path = C.SUBMISSIONS / f"{args.name}.csv"
    pd.DataFrame(
        {C.ID: ids, C.TARGET: score, C.FOLD: folds}
    ).to_csv(oof_path, index=False)
    pd.DataFrame({C.ID: test_ids, C.TARGET: test_score}).to_csv(
        test_path, index=False
    )
    fold_delta = [
        float(
            roc_auc_score(y[folds == fold], score[folds == fold])
            - roc_auc_score(
                y[folds == fold], reference[folds == fold]
            )
        )
        for fold in sorted(np.unique(folds))
    ]
    report = {
        "name": args.name,
        "base": args.base,
        "student": args.student,
        "extra": args.extra,
        "extra2": args.extra2,
        "a": args.a,
        "c": args.c,
        "d": args.d,
        "oof_auc": float(roc_auc_score(y, score)),
        "reference_auc": float(roc_auc_score(y, reference)),
        "mean_fold_delta_vs_reference": float(np.mean(fold_delta)),
        "fold_deltas_vs_reference": fold_delta,
        "folds_positive_vs_reference": int(
            sum(delta > 0 for delta in fold_delta)
        ),
        "rho_test_reference": float(
            spearmanr(test_score, reference_test).statistic
        ),
        "md5": hashlib.md5(test_path.read_bytes()).hexdigest(),
    }
    (C.LOGS / f"{args.name}.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
