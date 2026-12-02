#!/usr/bin/env python3
"""Per-fold report for candidate submissions / OOF pairs.

Prints fold-wise AUC, fold mean, pooled AUC and the paired delta vs the core
(reconstructed blend_final). Fold-mean deltas with a paired SE are the honest
comparison between fixed candidates; weights chosen on the full OOF are still
selection-optimistic, so the report also shows the fold spread.

    python src/metas_report.py c4_55 c6_cat_d60 soup1 ...
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from meta_mix import core_oof, r01


def load_labeled(name: str, truth: pd.DataFrame) -> np.ndarray:
    d = pd.read_csv(C.OOF / f"{name}_oof.csv")
    return truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()


def main() -> int:
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    core = core_oof(truth)
    core_folds = np.array([roc_auc_score(y[folds == k], core[folds == k]) for k in range(5)])
    print(f"{'candidate':22s} {'fold0':>9s} {'fold1':>9s} {'fold2':>9s} {'fold3':>9s} {'fold4':>9s} "
          f"{'mean':>10s} {'pooled':>10s} {'d_vs_core':>11s} {'SE':>8s}")
    print(f"{'core(recon)':22s} " + " ".join(f"{v:9.6f}" for v in core_folds) +
          f" {core_folds.mean():10.7f} {roc_auc_score(y, core):10.7f} {'-':>11s} {'-':>8s}")
    for name in sys.argv[1:]:
        try:
            o = load_labeled(name, truth)
        except FileNotFoundError:
            print(f"{name:22s} (no oof file)")
            continue
        if not np.isfinite(o).all():
            print(f"{name:22s} (incomplete OOF -> skipped)")
            continue
        f = np.array([roc_auc_score(y[folds == k], o[folds == k]) for k in range(5)])
        d = f - core_folds
        se = d.std(ddof=1) / np.sqrt(len(d))
        print(f"{name:22s} " + " ".join(f"{v:9.6f}" for v in f) +
              f" {f.mean():10.7f} {roc_auc_score(y, o):10.7f} {d.mean():+11.2e} {se:8.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
