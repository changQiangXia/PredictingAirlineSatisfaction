#!/usr/bin/env python3
"""Rank-average two TabPFN members (fine-tuned + zero-shot) into one super-member.

Motivation: on fold 0 the fine-tuned member (`ftpfn_fd10_full`) and the public
zero-shot 3-seed ensemble (`ab_pfn_catfd10`) are only rho=0.984 apart and their
rank average scores +8.8e-5 above the stronger of the two, i.e. the two TabPFN
lineages carry complementary signal.

    python src/make_super_member.py --a shared/oof_ab_pfn_catfd10.npy \
        --a-test shared/test_ab_pfn_catfd10.npy --b ftpfn_fd10_full --out tpfn_super
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="npy OOF of member A (train order)")
    ap.add_argument("--a-test", required=True, help="npy test of member A")
    ap.add_argument("--b", required=True, help="assembled member name for B (oof/<b>_oof.csv, shared/test_ft_<b>.npy)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wa", type=float, default=0.5)
    args = ap.parse_args()

    tr = pd.read_csv(C.INPUT / "train.csv", usecols=["id", C.TARGET])
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    oa = np.load(C.ROOT / args.a)
    ta = np.load(C.ROOT / args.a_test)
    d = pd.read_csv(C.OOF / f"{args.b}_oof.csv")
    col = [c for c in d.columns if c not in ("id", "fold")][0]
    ob = d.set_index("id")[col].reindex(tr["id"]).to_numpy()
    tb = np.load(C.ROOT / "shared" / f"test_ft_{args.b}.npy")

    f = lambda v: rankdata(v) / len(v)
    o = args.wa * f(oa) + (1 - args.wa) * f(ob)
    t = args.wa * f(ta) + (1 - args.wa) * f(tb)

    fm = lambda v: float(np.mean([roc_auc_score(y[folds == k], v[folds == k]) for k in np.unique(folds)]))
    print(f"[auc] A {fm(oa):.6f} | B {fm(ob):.6f} | super {fm(o):.6f} "
          f"| pooled super {roc_auc_score(y, o):.6f}")
    print(f"[rho] A-B {spearmanr(oa, ob).statistic:.5f}")

    pd.DataFrame({"id": tr["id"], C.TARGET: o, C.FOLD: folds}).to_csv(C.OOF / f"{args.out}_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, C.TARGET: rankdata(t) / len(t)}).to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    print(f"[write] oof/{args.out}_oof.csv + submissions/{args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
