#!/usr/bin/env python3
"""Our own gated composition: 4 of our members + our own teacher, with the public
'reversed disagreement gate' (less teacher where members disagree).

Everything is ours (no public submission files are used as members):
  members  = anchor (mix_s31_25), lgbm15_core, ft TabPFN, ab_pfn_catfd10
  teacher  = anchor

OOF is used to pick the dose; the same recipe is then written on the test ranks.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def load(name):
    d = pd.read_csv(C.OOF / f"{name}_oof.csv")
    col = [c for c in d.columns if c not in ("id", "fold")][0]
    return d.set_index("id")[col]


def load_test(name):
    d = pd.read_csv(C.SUBMISSIONS / f"{name}.csv")
    return d.set_index("id")[C.TARGET]


def pct(v):
    return (rankdata(np.asarray(v, float)) - 0.5) / len(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="own_compose_v1")
    args = ap.parse_args()

    tr = pd.read_csv(C.INPUT / "train.csv", usecols=["id", C.TARGET])
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    names = ["mix_s31_25", "lgbm15_core", "ftpfn_fd10_full", "ab_pfn_catfd10"]
    O = {}
    T = {}
    for n in names:
        o = load(n)
        O[n] = pct(o.reindex(tr["id"]).to_numpy())
        t = load_test(n)
        T[n] = pct(t.reindex(test_ids).to_numpy())
    teacher_o, teacher_t = O["mix_s31_25"], T["mix_s31_25"]
    Mo = np.column_stack([O[n] for n in names])
    Mt = np.column_stack([T[n] for n in names])
    do, dt = pct(Mo.std(1)), pct(Mt.std(1))

    def score(M, teacher, w):
        return pct(((1 - w)[:, None] * M + w[:, None] * teacher[:, None]).mean(1))

    best = None
    for tw in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        for amp in [0.0, -0.05, -0.10, 0.05]:
            wo = np.clip(tw + amp * (do - 0.5), 0, 1)
            s = score(Mo, teacher_o, wo)
            auc = roc_auc_score(y, s)
            fm = float(np.mean([roc_auc_score(y[folds == k], s[folds == k]) for k in np.unique(folds)]))
            print(f"  teacher_w={tw:.2f} amp={amp:+.2f} | pooled {auc:.6f} fold-mean {fm:.6f}", flush=True)
            if best is None or fm > best[0]:
                best = (fm, tw, amp)
    fm, tw, amp = best
    print(f"[best] teacher_w={tw:.2f} amp={amp:+.2f} fold-mean {fm:.6f}")
    wo, wt = np.clip(tw + amp * (do - 0.5), 0, 1), np.clip(tw + amp * (dt - 0.5), 0, 1)
    pd.DataFrame({"id": tr["id"], C.TARGET: score(Mo, teacher_o, wo), C.FOLD: folds}).to_csv(
        C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, C.TARGET: score(Mt, teacher_t, wt)}).to_csv(
        C.SUBMISSIONS / f"{args.name}.csv", index=False)
    print(f"[write] oof/{args.name}_oof.csv + submissions/{args.name}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
