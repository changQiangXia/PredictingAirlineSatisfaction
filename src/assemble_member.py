#!/usr/bin/env python3
"""Assemble a chunked per-fold member (fine-tuned TabPFN etc.) into pool artifacts.

Reads ``oof/<name>_f<k>_oof.csv`` + ``preds/<name>_f<k>_test.npy`` written by
``src/finetune_tabpfn_s6e10.py`` and produces:

  * ``oof/<name>_oof.csv``          (id, satisfaction, fold) - full shared-split OOF
  * ``submissions/<name>.csv``      (fold-averaged test prediction, rank scaled)
  * ``shared/oof_<prefix>_<name>.npy`` / ``shared/test_<prefix>_<name>.npy``
    so ``pool_nn_stack.py`` / stack scripts can use it as a pool member

Also reports fold-mean AUC, pooled AUC and rank correlation against the anchor
(``oof/mix_s31_25_oof.csv`` by default) so the marginal value is visible before
anything is stacked or submitted.
"""

from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--prefix", default="ft")
    ap.add_argument("--anchor", default="oof/mix_s31_25_oof.csv")
    ap.add_argument("--rank-out", type=int, default=0, help="1 = write rank-scaled test preds (default raw)")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", C.TARGET])
    y = truth[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    files = sorted(glob.glob(str(C.OOF / f"{args.name}_f*_oof.csv")))
    if not files:
        raise SystemExit(f"no per-fold OOF files for {args.name}")
    oof = pd.Series(np.nan, index=truth["id"].to_numpy())
    id_to_pos = pd.Series(np.arange(len(truth)), index=truth["id"].to_numpy())
    test_parts = []
    for f in files:
        k = int(f.rsplit("_f", 1)[1].split("_")[0])
        d = pd.read_csv(f)
        col = [c for c in d.columns if c != "id"][0]
        s = d.set_index("id")[col].astype(float)
        oof.loc[s.index] = s.to_numpy()
        idx = id_to_pos.loc[s.index].to_numpy()
        t = C.ROOT / "preds" / f"{args.name}_f{k}_test.npy"
        if t.exists():
            test_parts.append(np.load(t))
        print(f"[info] fold {k}: {len(s):,} rows  fold AUC {roc_auc_score(y[idx], s.to_numpy()):.6f}")

    if oof.isna().any():
        raise SystemExit(f"{int(oof.isna().sum()):,} train rows have no OOF prediction")
    o = oof.to_numpy()
    fold_auc = float(np.mean([roc_auc_score(y[folds == k], o[folds == k]) for k in np.unique(folds)]))
    pooled = float(roc_auc_score(y, o))
    print(f"[result] {args.name}: fold-mean OOF {fold_auc:.6f} | pooled OOF {pooled:.6f}")

    anchor_path = C.ROOT / args.anchor
    if anchor_path.exists():
        a = pd.read_csv(anchor_path)
        col = [c for c in a.columns if c not in ("id", "fold")][0]
        a = a.set_index("id")[col].reindex(truth["id"]).to_numpy()
        print(f"[rho] vs anchor {anchor_path.name}: {spearmanr(a, o).statistic:.6f}")

    C.OOF.mkdir(exist_ok=True)
    pd.DataFrame({"id": truth["id"], C.TARGET: o, C.FOLD: folds}).to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    (C.ROOT / "shared").mkdir(exist_ok=True)
    np.save(C.ROOT / "shared" / f"oof_{args.prefix}_{args.name}.npy", o)
    if test_parts:
        p_te = np.mean(test_parts, axis=0)
        np.save(C.ROOT / "shared" / f"test_{args.prefix}_{args.name}.npy", p_te)
        out = rankdata(p_te) / len(p_te) if args.rank_out else p_te
        pd.DataFrame({"id": test_ids, C.TARGET: out}).to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
        print(f"[write] submissions/{args.name}.csv from {len(test_parts)} folds")
    else:
        print("[warn] no test predictions found; pool OOF only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
