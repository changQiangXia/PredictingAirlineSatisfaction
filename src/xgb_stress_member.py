#!/usr/bin/env python3
"""Train a GPU XGB member with delay-per-distance operational stress features."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_stress(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    departure = out["departure_delay_in_minutes"].fillna(0)
    arrival = out["arrival_delay_in_minutes"].fillna(departure)
    distance_per_100 = out["flight_distance"].clip(lower=1) / 100.0
    out["stress_total"] = np.log1p((departure + arrival) / 2.0 / distance_per_100)
    out["stress_dep"] = np.log1p(departure / distance_per_100)
    out["stress_arr"] = np.log1p(arrival / distance_per_100)
    out["stress_active"] = ((departure + arrival) > 0).astype(np.int8)
    return out


def matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    out = frame[columns].copy()
    for column in out.columns:
        if str(out[column].dtype) == "category":
            out[column] = out[column].cat.codes
    return out.fillna(0.0).to_numpy(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="xgb_stress")
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--min-child-weight", type=float, default=100.0)
    ap.add_argument("--colsample", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    import xgboost as xgb

    train_raw = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    test_raw = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    train = add_stress(train_raw)
    test = add_stress(test_raw)
    y = train[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = train[C.FOLD].to_numpy()
    columns = [c for c in test.columns if c not in (C.ID, C.FOLD, C.TARGET)]
    x_train = matrix(train, columns)
    x_test = matrix(test, columns)

    oof = np.zeros(len(train), dtype=np.float64)
    test_pred = np.zeros(len(test), dtype=np.float64)
    per_fold = []
    started = time.time()
    for fold in sorted(np.unique(folds)):
        fit = np.where(folds != fold)[0]
        valid = np.where(folds == fold)[0]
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
        model.fit(x_train[fit], y[fit], verbose=False)
        oof[valid] = model.predict_proba(x_train[valid])[:, 1]
        fold_test = model.predict_proba(x_test)[:, 1]
        test_pred += fold_test / len(np.unique(folds))
        auc = float(roc_auc_score(y[valid], oof[valid]))
        per_fold.append({"fold": int(fold), "auc": auc})
        print(f"[fold {fold}] AUC {auc:.7f} elapsed={(time.time()-started)/60:.2f}m", flush=True)

    oof_path = C.OOF / f"{args.name}_oof.csv"
    test_path = C.SUBMISSIONS / f"{args.name}.csv"
    pd.DataFrame({C.ID: train[C.ID], C.TARGET: oof, C.FOLD: folds}).to_csv(oof_path, index=False)
    pd.DataFrame({C.ID: test[C.ID], C.TARGET: test_pred}).to_csv(test_path, index=False)
    meta = {
        "name": args.name,
        "oof_auc": float(roc_auc_score(y, oof)),
        "per_fold": per_fold,
        "features": len(columns),
        "stress_features": ["stress_total", "stress_dep", "stress_arr", "stress_active"],
        "params": {
            "trees": args.trees,
            "depth": args.depth,
            "lr": args.lr,
            "min_child_weight": args.min_child_weight,
            "colsample": args.colsample,
            "seed": args.seed,
        },
        "md5": md5(test_path),
    }
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
