#!/usr/bin/env python3
"""Four-class source/target auxiliary model for domain-contrastive training.

Classes are:
  0: synthetic target negative
  1: synthetic target positive
  2: original target negative
  3: original target positive

The primary score is the synthetic-conditional positive probability,
``p1 / (p0 + p1)``.  The original classes act as an auxiliary task and as
additional labelled supervision; they are not appended as ordinary binary
samples.
"""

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

ORIG_TARGET_MAP = {"satisfied": 1, "neutral or dissatisfied": 0}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_original_features() -> tuple[pd.DataFrame, np.ndarray]:
    frames = []
    targets = []
    for filename in ("train.csv", "test.csv"):
        raw = pd.read_csv(C.ROOT / "external" / "original" / filename)
        raw = raw.drop(
            columns=[c for c in raw.columns if str(c).startswith("Unnamed")],
            errors="ignore",
        )
        raw.columns = [C.slug(c) for c in raw.columns]
        target = raw.pop(C.TARGET).map(ORIG_TARGET_MAP).astype(np.int8)
        raw = raw.drop(columns=[C.ID, "inflight_service"], errors="ignore")
        frames.append(C.FEATURE_SETS["v1"](raw))
        targets.append(target.to_numpy())
    return (
        pd.concat(frames, ignore_index=True),
        np.concatenate(targets).astype(np.int8),
    )


def encode_matrix(
    synthetic_train: pd.DataFrame,
    synthetic_test: pd.DataFrame,
    original: pd.DataFrame,
    columns: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xtr = synthetic_train[columns].copy()
    xte = synthetic_test[columns].copy()
    xo = original[columns].copy()
    for column in columns:
        series = [xtr[column], xte[column], xo[column]]
        if any(str(frame.dtype).startswith(("object", "string", "category")) for frame in series):
            categories = pd.Index(
                sorted(
                    set(xtr[column].astype(str))
                    | set(xte[column].astype(str))
                    | set(xo[column].astype(str))
                )
            )
            xtr[column] = (
                pd.Categorical(xtr[column].astype(str), categories=categories)
                .codes.astype(np.float32)
            )
            xte[column] = (
                pd.Categorical(xte[column].astype(str), categories=categories)
                .codes.astype(np.float32)
            )
            xo[column] = (
                pd.Categorical(xo[column].astype(str), categories=categories)
                .codes.astype(np.float32)
            )
    return (
        xtr.fillna(0.0).to_numpy(np.float32),
        xte.fillna(0.0).to_numpy(np.float32),
        xo.fillna(0.0).to_numpy(np.float32),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="domain_mc4")
    ap.add_argument("--folds", nargs="*", type=int, default=[0])
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--min-child-weight", type=float, default=100.0)
    ap.add_argument("--colsample", type=float, default=0.30)
    ap.add_argument(
        "--class-mode",
        choices=["four", "three"],
        default="four",
        help="four preserves original labels; three uses original as a source class",
    )
    ap.add_argument(
        "--original-weight",
        type=float,
        default=1.0,
        help="sample weight applied to original-data rows",
    )
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    import xgboost as xgb

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    original, y_original = build_original_features()
    train_ids = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID])[C.ID]
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID]
    y = (
        tr[C.TARGET]
        .astype(str)
        .str.lower()
        .eq("true")
        .to_numpy(dtype=np.int8)
    )
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[
        C.FOLD
    ].to_numpy()

    common = [
        column
        for column in tr.columns
        if column in original.columns
        and column not in (C.ID, C.FOLD, C.TARGET)
        and not column.startswith("orig_")
    ]
    x_syn, x_test, x_orig = encode_matrix(tr, te, original, common)
    print(
        f"[info] synthetic={x_syn.shape}, original={x_orig.shape}, "
        f"test={x_test.shape}, common features={len(common)}",
        flush=True,
    )

    for fold in args.folds:
        started = time.time()
        fit = np.flatnonzero(folds != fold)
        valid = np.flatnonzero(folds == fold)
        x_fit = np.vstack([x_syn[fit], x_orig])
        if args.class_mode == "four":
            class_target = np.concatenate(
                [y[fit], 2 + y_original]
            ).astype(np.int8)
            num_class = 4
        else:
            class_target = np.concatenate(
                [y[fit], np.full(len(y_original), 2, dtype=np.int8)]
            ).astype(np.int8)
            num_class = 3
        weight = np.concatenate(
            [
                np.ones(len(fit), dtype=np.float32),
                np.full(
                    len(y_original), args.original_weight, dtype=np.float32
                ),
            ]
        )
        dtrain = xgb.DMatrix(
            x_fit, label=class_target, weight=weight
        )
        del x_fit
        params = {
            "objective": "multi:softprob",
            "num_class": num_class,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "device": "cuda",
            "max_depth": args.depth,
            "eta": args.lr,
            "min_child_weight": args.min_child_weight,
            "subsample": 0.80,
            "colsample_bytree": args.colsample,
            "reg_lambda": 5.0,
            "max_bin": 256,
            "nthread": 8,
            "seed": args.seed + int(fold),
        }
        model = xgb.train(params, dtrain, num_boost_round=args.trees)
        p_valid = model.predict(xgb.DMatrix(x_syn[valid]))
        p_test = model.predict(xgb.DMatrix(x_test))
        eps = 1e-7
        synthetic_valid = p_valid[:, 1] / np.clip(
            p_valid[:, 0] + p_valid[:, 1], eps, None
        )
        synthetic_test = p_test[:, 1] / np.clip(
            p_test[:, 0] + p_test[:, 1], eps, None
        )
        scores = {
            "syn_norm": (synthetic_valid, synthetic_test),
        }
        if args.class_mode == "four":
            original_conditional_valid = p_valid[:, 3] / np.clip(
                p_valid[:, 2] + p_valid[:, 3], eps, None
            )
            original_conditional_test = p_test[:, 3] / np.clip(
                p_test[:, 2] + p_test[:, 3], eps, None
            )
            combined_valid = p_valid[:, 1] + p_valid[:, 3]
            combined_test = p_test[:, 1] + p_test[:, 3]

            def logit(values: np.ndarray) -> np.ndarray:
                values = np.clip(values, eps, 1.0 - eps)
                return np.log(values / (1.0 - values))

            scores["combined"] = (combined_valid, combined_test)
            scores["source_contrast"] = (
                logit(synthetic_valid) - logit(original_conditional_valid),
                logit(synthetic_test) - logit(original_conditional_test),
            )
        for suffix, (valid_score, test_score) in scores.items():
            pd.DataFrame(
                {
                    C.ID: train_ids.to_numpy()[valid],
                    C.TARGET: valid_score,
                }
            ).to_csv(C.OOF / f"{args.name}_{suffix}_f{fold}_oof.csv", index=False)
            np.save(
                C.ROOT / "preds" / f"{args.name}_{suffix}_f{fold}_test.npy",
                test_score,
            )
            auc = roc_auc_score(y[valid], rankdata(valid_score))
            print(
                f"[fold {fold}:{suffix}] AUC {auc:.7f}, "
                f"elapsed={(time.time()-started)/60:.2f}m",
                flush=True,
            )

        metadata = {
            "name": args.name,
            "fold": int(fold),
            "class_mode": args.class_mode,
            "original_weight": args.original_weight,
            "features": common,
            "trees": args.trees,
            "depth": args.depth,
            "lr": args.lr,
            "min_child_weight": args.min_child_weight,
            "colsample": args.colsample,
            "seed": args.seed,
            "scores": {
                suffix: float(roc_auc_score(y[valid], rankdata(values[0])))
                for suffix, values in scores.items()
            },
            "test_md5": {
                suffix: md5(
                    C.ROOT
                    / "preds"
                    / f"{args.name}_{suffix}_f{fold}_test.npy"
                )
                for suffix in scores
            },
        }
        (C.LOGS / f"{args.name}_f{fold}.json").write_text(
            json.dumps(metadata, indent=2)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
