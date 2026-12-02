#!/usr/bin/env python3
"""Reconstruct a blend's OOF from its saved weights.

blend.py writes only the submission (its weights are what matter for the test
file). Residual boosting needs the blend's out-of-fold prediction for every
*training* row, so rebuild it here from the weights JSON + component OOF files.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from scipy.stats import rankdata

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-json", required=True)
    ap.add_argument("--out", required=True, help="output run name -> oof/<name>_oof.csv")
    args = ap.parse_args()

    spec = json.loads((C.LOGS / args.weights_json).read_text())
    weights = spec["weights"]

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    acc, folds, ids = None, None, None
    for run, w in weights.items():
        d = pd.read_csv(C.OOF / f"{run}_oof.csv")
        if acc is None:
            ids = d[C.ID].to_numpy()
            folds = d[C.FOLD].to_numpy()
            acc = rankdata(d[C.TARGET].to_numpy()) / len(d) * w
        else:
            assert (d[C.ID].to_numpy() == ids).all(), f"{run} not aligned"
            acc = acc + rankdata(d[C.TARGET].to_numpy()) / len(d) * w

    y = pd.DataFrame({C.ID: ids}).merge(truth, on=C.ID, how="left")[C.TARGET] \
        .astype(str).str.lower().eq("true").astype(int).to_numpy()
    from sklearn.metrics import roc_auc_score
    print(f"[info] reconstructed blend OOF AUC = {roc_auc_score(y, acc):.6f} "
          f"(weights file expects {spec['oof_auc']:.6f})")

    out = pd.DataFrame({C.ID: ids, C.TARGET: acc, C.FOLD: folds})
    out.to_csv(C.OOF / f"{args.out}_oof.csv", index=False)
    print(f"[info] wrote oof/{args.out}_oof.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
