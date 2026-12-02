#!/usr/bin/env python3
"""Nested audit of the two-residual correction around famBag7.

For every held-out fold, select the two residual weights on the other four
folds, then score the held-out fold without touching its labels.  The audit is
repeated with leave-one-seed-out noise and student bags to separate a real
correction from seed-specific OOF selection.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import s6e10_common as C


def read_oof(path: Path, ids: pd.Series) -> np.ndarray:
    frame = pd.read_csv(path)
    values = frame.set_index(C.ID)[C.TARGET].reindex(ids).to_numpy(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"missing or non-finite OOF values in {path}")
    return values


def rank_per_fold(values: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float64)
    for fold in np.unique(folds):
        ix = np.flatnonzero(folds == fold)
        out[ix] = rankdata(values[ix], method="average") / len(ix)
    return out


def fast_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUC with tie-aware average ranks."""
    y = np.asarray(y, dtype=np.int8)
    score = np.asarray(score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes")
    positive_rank_sum = rankdata(score, method="average")[y == 1].sum()
    return float(
        (positive_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def score(
    base: np.ndarray,
    student: np.ndarray,
    noise: np.ndarray,
    a: float,
    b: float,
) -> np.ndarray:
    return base + a * (base - student) + b * (base - noise)


def select_weights(
    y: np.ndarray,
    base: np.ndarray,
    student: np.ndarray,
    noise: np.ndarray,
) -> tuple[float, float, float]:
    best = (-1.0, 0.0, 0.0)
    for a, b in itertools.product(
        np.arange(0.00, 0.451, 0.05),
        np.arange(-0.35, 0.151, 0.05),
    ):
        auc = fast_auc(y, score(base, student, noise, float(a), float(b)))
        if auc > best[0]:
            best = (auc, float(a), float(b))

    center_a, center_b = best[1], best[2]
    for a, b in itertools.product(
        np.arange(max(0.0, center_a - 0.04), center_a + 0.041, 0.01),
        np.arange(center_b - 0.04, center_b + 0.041, 0.01),
    ):
        auc = fast_auc(y, score(base, student, noise, float(a), float(b)))
        if auc > best[0]:
            best = (auc, float(a), float(b))
    return best


def bag_variants(
    names: list[str], vectors: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    out = {"all": np.mean([rankdata(vectors[n]) for n in names], axis=0)}
    for held in names:
        keep = [n for n in names if n != held]
        out[f"without_{held}"] = np.mean(
            [rankdata(vectors[n]) for n in keep], axis=0
        )
    return out


def evaluate_variant(
    name: str,
    y: np.ndarray,
    folds: np.ndarray,
    base: np.ndarray,
    student: np.ndarray,
    noise: np.ndarray,
    b3_single: np.ndarray,
    b3_seed5: np.ndarray,
) -> dict:
    rows = []
    candidate = np.empty(len(y), dtype=np.float64)
    for fold in sorted(np.unique(folds)):
        fit = folds != fold
        valid = folds == fold
        insample, a, b = select_weights(
            y[fit], base[fit], student[fit], noise[fit]
        )
        candidate[valid] = score(
            base[valid], student[valid], noise[valid], a, b
        )
        rows.append(
            {
                "fold": int(fold),
                "a": a,
                "b": b,
                "fit_auc": insample,
                "candidate_auc": fast_auc(y[valid], candidate[valid]),
                "b3_single_auc": fast_auc(y[valid], b3_single[valid]),
                "b3_seed5_auc": fast_auc(y[valid], b3_seed5[valid]),
            }
        )
    for row in rows:
        row["delta_vs_b3_single"] = (
            row["candidate_auc"] - row["b3_single_auc"]
        )
        row["delta_vs_b3_seed5"] = (
            row["candidate_auc"] - row["b3_seed5_auc"]
        )

    delta_single = np.array([r["delta_vs_b3_single"] for r in rows])
    delta_seed5 = np.array([r["delta_vs_b3_seed5"] for r in rows])
    return {
        "variant": name,
        "selected": rows,
        "nested_candidate_auc": fast_auc(y, candidate),
        "nested_delta_vs_b1": fast_auc(y, candidate)
        - fast_auc(y, base),
        "nested_delta_vs_b3_single": fast_auc(y, candidate)
        - fast_auc(y, b3_single),
        "nested_delta_vs_b3_seed5": fast_auc(y, candidate)
        - fast_auc(y, b3_seed5),
        "mean_delta_vs_b3_single": float(delta_single.mean()),
        "sd_delta_vs_b3_single": float(delta_single.std(ddof=1)),
        "folds_positive_vs_b3_single": int((delta_single > 0).sum()),
        "mean_delta_vs_b3_seed5": float(delta_seed5.mean()),
        "sd_delta_vs_b3_seed5": float(delta_seed5.std(ddof=1)),
        "folds_positive_vs_b3_seed5": int((delta_seed5 > 0).sum()),
    }


def bootstrap_delta(
    y: np.ndarray,
    folds: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    fold_indices = [np.flatnonzero(folds == fold) for fold in np.unique(folds)]
    values = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        take = np.concatenate(
            [rng.choice(ix, size=len(ix), replace=True) for ix in fold_indices]
        )
        values[i] = fast_auc(y[take], candidate[take]) - fast_auc(
            y[take], baseline[take]
        )
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {
        "mean": float(values.mean()),
        "sd": float(values.std()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_better": float((values > 0).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="logs/nested_residual_audit.json")
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261031)
    ap.add_argument(
        "--scope",
        choices=["primary", "all"],
        default="all",
        help="primary is the cheap kill test; all also audits seed-bag leave-one-outs",
    )
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    ids = truth[C.ID]
    y = (
        truth[C.TARGET]
        .astype(str)
        .str.lower()
        .eq("true")
        .to_numpy(dtype=np.int8)
    )
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[
        C.FOLD
    ].to_numpy()

    base = rank_per_fold(
        read_oof(C.OOF / "famBag7_clean_conf_oof.csv", ids), folds
    )
    b3_single = read_oof(C.OOF / "fam_clean_negstu_t05_oof.csv", ids)
    b3_seed5 = read_oof(C.OOF / "fam_clean_negstu_seedavg5_oof.csv", ids)

    student_names = ["s042", "s142", "s242", "s342", "s442"]
    student_vectors = {
        name: read_oof(
            C.OOF
            / (
                "a03_tail_s05_w05_oof.csv"
                if name == "s042"
                else f"a03_tail_s05_w05_{name}_oof.csv"
            ),
            ids,
        )
        for name in student_names
    }
    noise_names = [str(seed) for seed in range(2026, 2031)]
    noise_vectors = {
        name: read_oof(
            C.OOF
            / (
                "xgb_noise_flip05_oof.csv"
                if name == "2026"
                else f"xgb_noise_flip05_s{name}_oof.csv"
            ),
            ids,
        )
        for name in noise_names
    }
    students = bag_variants(student_names, student_vectors)
    noises = bag_variants(noise_names, noise_vectors)

    all_student = students["all"]
    all_noise = noises["all"]
    variants = {
        "primary": (all_student, all_noise),
        **{
            f"student_without_{name}": (students[f"without_{name}"], all_noise)
            for name in student_names
        },
        **{
            f"noise_without_{name}": (all_student, noises[f"without_{name}"])
            for name in noise_names
        },
    }
    if args.scope == "primary":
        variants = {"primary": variants["primary"]}

    results = []
    primary_candidate = None
    output = C.ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_suffix(".checkpoint.json")
    for name, (student_raw, noise_raw) in variants.items():
        student = rank_per_fold(student_raw, folds)
        noise = rank_per_fold(noise_raw, folds)
        result = evaluate_variant(
            name,
            y,
            folds,
            base,
            student,
            noise,
            b3_single,
            b3_seed5,
        )
        results.append(result)
        print(
            f"[{name}] vs B3 single: mean {result['mean_delta_vs_b3_single']:+.2e}, "
            f"{result['folds_positive_vs_b3_single']}/5 folds; "
            f"vs seed5: mean {result['mean_delta_vs_b3_seed5']:+.2e}, "
            f"{result['folds_positive_vs_b3_seed5']}/5 folds",
            flush=True,
        )
        if name == "primary":
            primary_candidate = np.empty(len(y), dtype=np.float64)
            for fold in sorted(np.unique(folds)):
                valid = folds == fold
                selected = next(
                    row for row in result["selected"] if row["fold"] == fold
                )
                primary_candidate[valid] = score(
                    base[valid],
                    student[valid],
                    noise[valid],
                    selected["a"],
                    selected["b"],
                )
        checkpoint.write_text(
            json.dumps(
                {
                    "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                    "scope": args.scope,
                    "completed_variants": [row["variant"] for row in results],
                    "variants": results,
                },
                indent=2,
            )
        )

    if primary_candidate is None:
        raise RuntimeError("primary variant did not run")
    boot_single = bootstrap_delta(
        y,
        folds,
        primary_candidate,
        b3_single,
        args.bootstrap,
        args.seed,
    )
    boot_seed5 = bootstrap_delta(
        y,
        folds,
        primary_candidate,
        b3_seed5,
        args.bootstrap,
        args.seed + 1,
    )

    means_single = np.array(
        [r["mean_delta_vs_b3_single"] for r in results], dtype=np.float64
    )
    means_seed5 = np.array(
        [r["mean_delta_vs_b3_seed5"] for r in results], dtype=np.float64
    )
    gate = {
        "min_mean_delta": 5e-6,
        "min_positive_variants_vs_single": 9,
        "min_positive_variants_vs_seed5": 9,
        "bootstrap_ci_low_positive": True,
    }
    if args.scope == "primary":
        passed = bool(
            results[0]["mean_delta_vs_b3_single"] >= gate["min_mean_delta"]
            and results[0]["mean_delta_vs_b3_seed5"] >= gate["min_mean_delta"]
            and results[0]["folds_positive_vs_b3_single"] >= 4
            and results[0]["folds_positive_vs_b3_seed5"] >= 4
            and boot_single["ci95_low"] > 0
            and boot_seed5["ci95_low"] > 0
        )
    else:
        passed = bool(
            np.median(means_single) >= gate["min_mean_delta"]
            and np.median(means_seed5) >= gate["min_mean_delta"]
            and (means_single > 0).sum() >= gate["min_positive_variants_vs_single"]
            and (means_seed5 > 0).sum() >= gate["min_positive_variants_vs_seed5"]
            and boot_single["ci95_low"] > 0
            and boot_seed5["ci95_low"] > 0
        )
    report = {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "metric": "ROC AUC",
        "selection": "nested leave-one-fold-out; component ranks normalized within each fold",
        "primary_formula": (
            "rank(famBag7_clean_conf) "
            "+ a * (rank(famBag7_clean_conf) - rank(student_seed_bag)) "
            "+ b * (rank(famBag7_clean_conf) - rank(noise_flip_bag))"
        ),
        "variants": results,
        "aggregate": {
            "n_variants": len(results),
            "mean_delta_vs_b3_single": float(means_single.mean()),
            "median_delta_vs_b3_single": float(np.median(means_single)),
            "positive_variants_vs_b3_single": int((means_single > 0).sum()),
            "mean_delta_vs_b3_seed5": float(means_seed5.mean()),
            "median_delta_vs_b3_seed5": float(np.median(means_seed5)),
            "positive_variants_vs_b3_seed5": int((means_seed5 > 0).sum()),
        },
        "primary_bootstrap": {
            "vs_b3_single": boot_single,
            "vs_b3_seed5": boot_seed5,
        },
        "gate": gate,
        "passed": passed,
    }
    output.write_text(json.dumps(report, indent=2))
    checkpoint.unlink(missing_ok=True)
    print(json.dumps(report["aggregate"], indent=2))
    print(json.dumps(report["primary_bootstrap"], indent=2))
    print(f"[decision] {'PASS' if passed else 'CLOSE'} -> {output}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
