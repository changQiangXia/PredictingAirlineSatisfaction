#!/usr/bin/env python3
"""Merge chunked member runs (same model, disjoint --fold-list) into one member.

OOF values are taken from whichever chunk covered the fold; test predictions are
combined as a fold-count-weighted mean (each chunk's test file is a mean over
its own folds).

    python src/merge_chunks.py --names tabmA24 tabmB24 --out tabm_f10_ps24
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    truth[C.TARGET] = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int)
    oof = None
    origin = np.full(len(truth), -1)
    test_num = None
    test_den = 0.0
    all_folds = set()
    for name in args.names:
        meta = json.loads((C.LOGS / f"{name}.json").read_text())
        fl = meta.get("fold_list")
        if fl is None:  # older chunk logs: infer covered folds from non-zero OOF rows
            probe = pd.read_csv(C.OOF / f"{name}_oof.csv", usecols=[C.TARGET, C.FOLD])
            m = probe[C.TARGET].to_numpy() != 0.0
            fl = sorted({int(f) for f in probe[C.FOLD].to_numpy()[m]})
            print(f"[info] {name}: fold_list inferred from OOF values -> {fl}")
        fl = [int(f) for f in fl]
        all_folds.update(fl)
        d = pd.read_csv(C.OOF / f"{name}_oof.csv")[[C.ID, C.TARGET, C.FOLD]]
        d = truth[[C.ID]].merge(d, on=C.ID, how="left")
        m = d[C.FOLD].isin(fl).to_numpy()
        if oof is None:
            oof = np.zeros(len(d))
        if (origin[m] >= 0).any():
            raise SystemExit(f"fold overlap between chunks at {name}")
        oof[m] = d[C.TARGET].to_numpy()[m]
        origin[m] = 0
        t = pd.read_csv(C.SUBMISSIONS / f"{name}.csv")[[C.ID, C.TARGET]]
        if test_num is None:
            test_num = np.zeros(len(t))
        test_num += t[C.TARGET].to_numpy() * len(fl)
        test_den += len(fl)
        print(f"[info] {name}: folds={fl} rows={int(m.sum())}")

    cov = origin >= 0
    auc = roc_auc_score(truth[C.TARGET].to_numpy()[cov], oof[cov])
    print(f"[result] merged {len(args.names)} chunks, folds covered={int(cov.sum())}"
          f" / {len(truth)} rows -> OOF AUC = {auc:.6f}")
    fold_ids = pd.read_csv(C.INPUT / "train_folds10.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    pd.DataFrame({C.ID: truth[C.ID], C.TARGET: oof, C.FOLD: fold_ids}).to_csv(
        C.OOF / f"{args.out}_oof.csv", index=False)
    te = pd.read_csv(C.SUBMISSIONS / f"{args.names[0]}.csv")[[C.ID]]
    pd.DataFrame({C.ID: te[C.ID], C.TARGET: test_num / test_den}).to_csv(
        C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"{args.out}.json").write_text(json.dumps(
        dict(name=args.out, oof_auc=auc, chunks=args.names,
             fold_list=sorted(all_folds)),
        indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
