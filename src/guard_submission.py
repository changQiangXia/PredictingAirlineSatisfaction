#!/usr/bin/env python3
"""Efficient submission-format guard.

Equivalent in intent to the skill's submission_guard.py, but the skill version
does a duplicate-id check with list.count() (O(n^2)); on 300k rows that never
finishes. These checks are all O(n log n) or better.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--sample", required=True)
    args = ap.parse_args()

    errors, warnings, notes = [], [], []
    sub = pd.read_csv(args.submission)
    sample = pd.read_csv(args.sample)

    notes.append(f"submission rows={len(sub)} cols={list(sub.columns)}")
    notes.append(f"sample     rows={len(sample)} cols={list(sample.columns)}")

    if list(sub.columns) != list(sample.columns):
        if set(sub.columns) != set(sample.columns):
            errors.append(f"column set mismatch: sub={list(sub.columns)} sample={list(sample.columns)}")
        else:
            warnings.append("column order differs from sample_submission")

    if len(sub) != len(sample):
        errors.append(f"row count mismatch: {len(sub)} vs {len(sample)}")

    id_col = sample.columns[0]
    if id_col in sub.columns:
        s_ids, m_ids = sub[id_col].to_numpy(), sample[id_col].to_numpy()
        if len(s_ids) == len(m_ids) and (s_ids == m_ids).all():
            notes.append("ids identical to sample, same order")
        else:
            if set(s_ids) == set(m_ids):
                warnings.append("ids same set but different order than sample")
            else:
                errors.append("id set differs from sample_submission")
        dup = len(s_ids) - len(np.unique(s_ids))
        if dup:
            errors.append(f"{dup} duplicate ids")

    for c in sub.columns:
        if c == id_col:
            continue
        col = sub[c]
        if col.isna().any():
            errors.append(f"{c}: {int(col.isna().sum())} null values")
        if not np.issubdtype(col.dtype, np.number):
            errors.append(f"{c}: non-numeric dtype {col.dtype}")
            continue
        v = col.to_numpy(dtype=np.float64)
        notes.append(f"{c}: min={v.min():.6g} max={v.max():.6g} mean={v.mean():.6g} "
                     f"unique={len(np.unique(v))}")
        if np.isinf(v).any():
            errors.append(f"{c}: infinite values present")

    for n in notes:
        print(f"[info] {n}")
    for w in warnings:
        print(f"[warn] {w}")
    for e in errors:
        print(f"[error] {e}")
    print("[result] PASS" if not errors else f"[result] FAIL ({len(errors)} errors)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
