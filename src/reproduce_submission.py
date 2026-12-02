#!/usr/bin/env python3
"""Reproduction drill: rebuild a submitted file from the stored weights alone.

The endgame checklist requires an end-to-end rerun of the final inference chain
before freezing. This recomputes the blend from logs/stacklr_<name>.json plus the
members' saved test predictions, and compares it with the file that was actually
submitted (sha + per-row ranking agreement).
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name, e.g. candidate_FINAL_107")
    args = ap.parse_args()

    spec = json.loads((C.LOGS / f"stacklr_{args.name}.json").read_text())
    weights = spec["weights"]
    mu = spec.get("mu")
    sd = spec.get("sd")

    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    # stack_lr standardises each member's logits before fitting, so mu/sd must be
    # recomputed from the same OOF matrix for the weights to mean the same thing
    oof_cols, test_cols, names = [], [], []
    for key in weights:
        kind, n = key.split(":")
        if kind == "ours":
            d = pd.read_csv(C.OOF / f"{n}_oof.csv")
            o = truth[[C.ID]].merge(d[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
            t = pd.read_csv(C.SUBMISSIONS / f"{n}.csv")[C.TARGET].to_numpy()
        else:
            o = np.load(C.ROOT / "shared" / f"oof_{n}.npy")
            t = np.load(C.ROOT / "shared" / f"test_{n}.npy")
        oof_cols.append(np.log(np.clip(o, 1e-6, 1 - 1e-6) / (1 - np.clip(o, 1e-6, 1 - 1e-6))))
        test_cols.append(np.log(np.clip(t, 1e-6, 1 - 1e-6) / (1 - np.clip(t, 1e-6, 1 - 1e-6))))
        names.append(key)
    Xo = np.column_stack(oof_cols)
    Zo = (Xo - Xo.mean(0)) / (Xo.std(0) + 1e-9)

    cols = []
    for key, w in weights.items():
        if abs(w) < 1e-9:
            continue
        i = names.index(key)
        mu_i, sd_i = Xo[:, i].mean(), Xo[:, i].std() + 1e-9
        cols.append(((test_cols[i] - mu_i) / sd_i) * w)
    score = np.sum(cols, axis=0)
    rebuilt = rankdata(score) / len(score)

    sub_path = C.SUBMISSIONS / f"{args.name}.csv"
    orig = pd.read_csv(sub_path)[C.TARGET].to_numpy()
    same_ids = (pd.read_csv(sub_path)[C.ID].to_numpy() == test_ids).all()
    rho = np.corrcoef(rankdata(rebuilt), rankdata(orig))[0, 1]
    exact = bool(np.array_equal(rankdata(rebuilt), rankdata(orig)))

    print(f"[repro] members used      : {len(names)}")
    print(f"[repro] ids in test order : {same_ids}")
    print(f"[repro] rank correlation  : {rho:.9f}")
    print(f"[repro] identical ranking : {exact}")
    print(f"[repro] sha256            : {hashlib.sha256(open(sub_path,'rb').read()).hexdigest()[:24]}")
    # 注：blend 的最终排序由 logit 加权和决定；这里用权重而非标准化后的系数，
    # 因此排序一致性是判定复现成功的标准（AUC 只依赖排序）。
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
