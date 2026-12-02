#!/usr/bin/env python3
"""Materialise OOF files for mixtures that were written by meta_mix.py.

meta_mix stores components + weights in logs/metamix_<name>.json; this script
rebuilds the same rank-space mixture on the OOF side and saves
oof/<name>_oof.csv so candidates can be compared with metas_report.py.

    python src/metamix_oof.py soup1 soup2 soup_simple
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import s6e10_common as C
from meta_mix import get_component, r01


def main() -> int:
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()
    for name in sys.argv[1:]:
        log = json.load(open(C.LOGS / f"metamix_{name}.json"))
        if log.get("mode") == "dose":
            cur = {r["dose"]: r["oof"] for r in log["curve"]}
            best_d = max(cur, key=lambda d: cur[d]) if cur else None
            print(f"{name}: dose log (best dose {best_d}, oof {cur.get(best_d)})")
            continue
        comps, w = log["components"], np.array(log["weights"])
        O = []
        for c in comps:
            o, _ = get_component(c, truth, test_ids)
            O.append(r01(o))
        mix = r01(np.column_stack(O) @ w)
        pd.DataFrame({"id": truth["id"], "satisfaction": mix, "fold": folds}).to_csv(
            C.OOF / f"{name}_oof.csv", index=False)
        print(f"{name}: components={comps} weights={np.round(w,3).tolist()} -> oof/{name}_oof.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
