#!/usr/bin/env python3
"""Our own logit-space L2 logistic stack over a compact, deliberately diverse member set.

Members: our anchor, the new 15-fold tree member, our fine-tuned TabPFN, the public
best single TabPFNs and Kumo-large.  Nested 5-fold: LR is fit on the training folds only.

    python src/logit_stack.py --name stack_ours_v1 --C 0.003
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C

MEMBERS = [
    ("oof/mix_s31_25_oof.csv", "csv"),
    ("oof/lgbm15_core_oof.csv", "csv"),
    ("oof/xgb15_core_oof.csv", "csv"),
    ("oof/cat15_core_oof.csv", "csv"),
    ("oof/realmlp_f10_auxev_ps_oof.csv", "csv"),
    ("oof/lgbm_v4_auxev_oof.csv", "csv"),
    ("oof/cat_v9_crosses_gpu_oof.csv", "csv"),
    ("oof/lgbm_v5_lattice_oof.csv", "csv"),
    ("shared/oof_ft_ftpfn_fd10_full.npy", "npy"),
    ("shared/oof_ab_pfn_catfd10.npy", "npy"),
    ("shared/oof_ab_pfn_te_cnt.npy", "npy"),
    ("shared/oof_km_tabpfn_catfd10.npy", "npy"),
    ("shared/oof_tfm_kumolarge.npy", "npy"),
    ("shared/oof_tfm_tabpfn35.npy", "npy"),
    ("shared/oof_tfm_kumosmall.npy", "npy"),
    ("shared/oof_tfm_tabicl2.npy", "npy"),
    ("shared/oof_nj_nj03.npy", "npy"),
    ("shared/oof_nj_nj04.npy", "npy"),
]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="stack_ours_v1")
    ap.add_argument("--C", type=float, default=0.003)
    args = ap.parse_args()

    tr = pd.read_csv(C.INPUT / "train.csv", usecols=["id", C.TARGET])
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    X, Xt, names = [], [], []
    for path, kind in MEMBERS:
        if kind == "csv":
            d = pd.read_csv(C.ROOT / path)
            col = [c for c in d.columns if c not in ("id", "fold")][0]
            v = d.set_index("id")[col].reindex(tr["id"]).to_numpy()
            sub = C.SUBMISSIONS / (path.split("/")[-1].replace("_oof.csv", ".csv"))
            sd = pd.read_csv(sub).set_index("id")[C.TARGET].reindex(test_ids).to_numpy()
        else:
            v = np.load(C.ROOT / path)
            sd = np.load(C.ROOT / path.replace("oof_", "test_"))
        if not np.isfinite(v).all() or not np.isfinite(sd).all():
            print("[skip]", path)
            continue
        X.append(logit(v)); Xt.append(logit(sd)); names.append(path)
    X, Xt = np.column_stack(X), np.column_stack(Xt)
    print(f"[info] {len(names)} members", flush=True)
    for n, col in zip(names, X.T):
        print(f"   {n.split('/')[-1][:44]:<46s} rho-with-anchor {np.corrcoef(col, X[:,0])[0,1]:.4f}")

    oof = np.zeros(len(y))
    test = np.zeros(len(Xt))
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9
        m = LogisticRegression(C=args.C, max_iter=2000).fit((X[a] - mu) / sd, y[a])
        oof[b] = m.decision_function((X[b] - mu) / sd)
        test += m.decision_function((Xt - mu) / sd) / len(np.unique(folds))
    fm = float(np.mean([roc_auc_score(y[folds == k], oof[folds == k]) for k in np.unique(folds)]))
    print(f"[result] {args.name}: nested OOF {fm:.6f} | pooled {roc_auc_score(y, oof):.6f}")
    pd.DataFrame({"id": tr["id"], C.TARGET: rankdata(oof) / len(oof), C.FOLD: folds}).to_csv(
        C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, C.TARGET: rankdata(test) / len(test)}).to_csv(
        C.SUBMISSIONS / f"{args.name}.csv", index=False)
    np.save(C.ROOT / "shared" / f"oof_{args.name}.npy", rankdata(oof) / len(oof))
    np.save(C.ROOT / "shared" / f"test_{args.name}.npy", test)
    print(f"[write] oof/{args.name}_oof.csv + submissions/{args.name}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
