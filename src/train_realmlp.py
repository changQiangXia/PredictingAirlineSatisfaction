#!/usr/bin/env python3
"""Train our own RealMLP members (pytabkit RealMLP_TD) on the folded features.

RealMLP is the highest-weight member family in every public stack on this
board (goodpjw2008, megayak, Demidov all lean on it), so a locally trained
variant on our full feature matrix is the most promising addition we can make.

Emits oof/<name>_oof.csv + submissions/<name>.csv in the standard format.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-epochs", type=int, default=6)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arch", default="realmlp", choices=["realmlp", "tabm", "mlp_plr"])
    args = ap.parse_args()

    import torch
    from pytabkit import RealMLP_TD_Classifier
    try:
        from pytabkit import TabM_D_Classifier
    except Exception:
        TabM_D_Classifier = None
    try:
        from pytabkit import MLP_PLR_D_Classifier
    except Exception:
        MLP_PLR_D_Classifier = None

    ARCH = {"realmlp": RealMLP_TD_Classifier, "tabm": TabM_D_Classifier,
            "mlp_plr": MLP_PLR_D_Classifier}
    Cls = ARCH[args.arch]
    if Cls is None:
        raise SystemExit(f"{args.arch} not available in this pytabkit build")

    print(f"[info] torch {torch.__version__} cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = tr[C.FOLD].to_numpy()
    feats = [c for c in tr.columns if c not in (C.ID, C.FOLD, C.TARGET)]
    cat_ind = np.array([str(tr[c].dtype) == "category" for c in feats])

    X = tr[feats].copy()
    Xte = te[feats].copy()
    for c in [f for f, k in zip(feats, cat_ind) if k]:
        cats = X[c].cat.categories
        X[c] = X[c].cat.codes.astype(np.int32)
        Xte[c] = Xte[c].astype("category").cat.set_categories(cats).cat.codes.astype(np.int32)
    # simple robust conversion: everything to float32 with -1 for missing
    X = X.astype(np.float32).fillna(-1.0)
    Xte = Xte.astype(np.float32).fillna(-1.0)

    oof = np.zeros(len(X))
    test_pred = np.zeros(len(Xte))
    fold_list = sorted(np.unique(folds))
    if args.max_folds:
        fold_list = fold_list[: args.max_folds]
    t0 = time.time()

    for k in fold_list:
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        va_pred = np.zeros(len(va_idx))
        for s in args.seeds:
            clf = Cls(
                device=args.device, n_epochs=args.n_epochs, random_state=s, verbosity=0,
            )
            clf.fit(X.iloc[tr_idx].to_numpy(), y[tr_idx],
                    X.iloc[va_idx].to_numpy(), y[va_idx], cat_indicator=cat_ind)
            va_pred += clf.predict_proba(X.iloc[va_idx].to_numpy())[:, 1] / len(args.seeds)
            test_pred += clf.predict_proba(Xte.to_numpy())[:, 1] / (len(fold_list) * len(args.seeds))
        oof[va_idx] = va_pred
        print(f"   fold {k}: {roc_auc_score(y[va_idx], va_pred):.6f}  ({time.time()-t0:.0f}s)")

    mask = np.isin(folds, fold_list)
    auc = roc_auc_score(y[mask], oof[mask])
    print(f"[result] {args.name} OOF AUC = {auc:.6f}")
    pd.DataFrame({C.ID: tr[C.ID], C.TARGET: oof, C.FOLD: folds, "_scored": mask}) \
        .to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({C.ID: te[C.ID], C.TARGET: test_pred}) \
        .to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(
        dict(name=args.name, oof_auc=auc, n_epochs=args.n_epochs, seeds=args.seeds), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
