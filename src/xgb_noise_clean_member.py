#!/usr/bin/env python3
"""Train an XGB member after downweighting or flipping high-confidence label conflicts."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--teacher", default="oof/fam_clean_negstu_seedavg5_oof.csv")
    ap.add_argument("--quantile", type=float, default=0.05)
    ap.add_argument("--mode", choices=["down", "flip"], default="down")
    ap.add_argument("--down-weight", type=float, default=0.1)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--min-child-weight", type=float, default=100.0)
    ap.add_argument("--colsample", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    import xgboost as xgb

    train = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    test = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    y = train[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = train[C.FOLD].to_numpy()
    ids = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID])[C.ID]
    teacher = (
        pd.read_csv(C.ROOT / args.teacher)
        .set_index(C.ID)[C.TARGET]
        .reindex(ids)
        .to_numpy(np.float64)
    )
    teacher_rank = rankdata(teacher) / len(teacher)
    columns = [c for c in test.columns if c not in (C.ID, C.FOLD, C.TARGET)]

    def matrix(frame: pd.DataFrame) -> np.ndarray:
        out = frame[columns].copy()
        for column in out.columns:
            if str(out[column].dtype) == "category":
                out[column] = out[column].cat.codes
        return out.fillna(0.0).to_numpy(np.float32)

    x_train, x_test = matrix(train), matrix(test)
    oof = np.zeros(len(train), dtype=np.float64)
    test_pred = np.zeros(len(test), dtype=np.float64)
    per_fold = []
    started = time.time()
    for fold in sorted(np.unique(folds)):
        fit = np.where(folds != fold)[0]
        valid = np.where(folds == fold)[0]
        fit_y = y[fit].copy()
        weights = np.ones(len(fit), dtype=np.float64)
        confident = (teacher_rank[fit] >= 1.0 - args.quantile) | (
            teacher_rank[fit] <= args.quantile
        )
        conflict = confident & (fit_y != np.rint(teacher[fit]).astype(int))
        if args.mode == "down":
            weights[conflict] = args.down_weight
        else:
            fit_y[conflict] = 1 - fit_y[conflict]

        model = xgb.XGBClassifier(
            n_estimators=args.trees,
            max_depth=args.depth,
            learning_rate=args.lr,
            min_child_weight=args.min_child_weight,
            subsample=0.8,
            colsample_bytree=args.colsample,
            reg_lambda=5.0,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            device="cuda",
            max_bin=256,
            n_jobs=8,
            random_state=args.seed + int(fold),
        )
        model.fit(x_train[fit], fit_y, sample_weight=weights, verbose=False)
        oof[valid] = model.predict_proba(x_train[valid])[:, 1]
        test_pred += model.predict_proba(x_test)[:, 1] / len(np.unique(folds))
        auc = float(roc_auc_score(y[valid], oof[valid]))
        per_fold.append({
            "fold": int(fold),
            "auc": auc,
            "conflicts": int(conflict.sum()),
        })
        print(
            f"[fold {fold}] AUC {auc:.7f} conflicts={int(conflict.sum())} "
            f"elapsed={(time.time()-started)/60:.2f}m",
            flush=True,
        )

    oof_path = C.OOF / f"{args.name}_oof.csv"
    test_path = C.SUBMISSIONS / f"{args.name}.csv"
    pd.DataFrame({C.ID: train[C.ID], C.TARGET: oof, C.FOLD: folds}).to_csv(oof_path, index=False)
    pd.DataFrame({C.ID: test[C.ID], C.TARGET: test_pred}).to_csv(test_path, index=False)
    meta = {
        "name": args.name,
        "teacher": args.teacher,
        "quantile": args.quantile,
        "mode": args.mode,
        "down_weight": args.down_weight,
        "oof_auc": float(roc_auc_score(y, oof)),
        "per_fold": per_fold,
        "md5": md5(test_path),
    }
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
