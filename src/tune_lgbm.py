#!/usr/bin/env python3
"""Optuna search for LightGBM on a fixed set of folds.

Objective = mean validation AUC over the folds listed in --tune-folds. Tuning
on a subset of folds keeps each trial cheap; the winning configs are then
re-validated on all folds before any decision.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--features", default="v1")
    ap.add_argument("--te-cols", nargs="*", default=["flight_distance"])
    ap.add_argument("--orig-features", action="store_true", default=True)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--tune-folds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    import lightgbm as lgb

    train_raw, test_raw = C.load_raw()
    folds_df = __import__("pandas").read_csv(C.INPUT / "train_folds.csv", usecols=[C.ID, C.FOLD])
    train = train_raw.merge(folds_df, on=C.ID, how="left")
    train_f, test_f, feature_cols = C.build_features(train, test_raw, args.features)

    if args.orig_features:
        import pandas as pd

        tr_o = pd.read_csv(C.ROOT / "external" / "orig_features_train.csv")
        te_o = pd.read_csv(C.ROOT / "external" / "orig_features_test.csv")
        orig_cols = [c for c in tr_o.columns if c != C.ID]
        train_f = train_f.merge(tr_o, on=C.ID, how="left")
        test_f = test_f.merge(te_o, on=C.ID, how="left")
        feature_cols = feature_cols + orig_cols

    y = train_f[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = train_f[C.FOLD].to_numpy()
    cat_cols = [c for c in feature_cols if str(train_f[c].dtype) == "category"]
    source_cols = feature_cols + [c for c in args.te_cols if c not in feature_cols]

    # Pre-build the per-fold matrices once; TE is recomputed per fold but the
    # fold split itself is fixed, so this is stable across trials.
    prepared = {}
    for k in args.tune_folds:
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        x_tr = train_f.iloc[tr_idx][source_cols].copy()
        x_va = train_f.iloc[va_idx][source_cols].copy()
        x_te = test_f[source_cols].copy()
        te_cols = [c for c in args.te_cols if c in feature_cols]
        if te_cols:
            x_tr, x_va, x_te, te_new = C.add_te_columns(
                x_tr, x_va, x_te, te_cols, y[tr_idx], smoothing=20.0
            )
            keep = feature_cols + te_new
            x_tr, x_va = x_tr[keep], x_va[keep]
        else:
            x_tr, x_va = x_tr[feature_cols], x_va[feature_cols]
        prepared[k] = (x_tr, y[tr_idx], x_va, y[va_idx])
        print(f"[info] prepared fold {k}: train={len(tr_idx)} valid={len(va_idx)} cols={x_tr.shape[1]}")

    def objective(trial: optuna.Trial) -> float:
        params = dict(
            objective="binary",
            metric="auc",
            verbose=-1,
            num_threads=args.threads,
            seed=args.seed,
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
            num_leaves=trial.suggest_int("num_leaves", 24, 256, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 300, log=True),
            feature_fraction=trial.suggest_float("feature_fraction", 0.45, 1.0),
            bagging_fraction=trial.suggest_float("bagging_fraction", 0.6, 1.0),
            bagging_freq=1,
            lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
            lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
            min_split_gain=trial.suggest_float("min_split_gain", 0.0, 0.2),
            max_bin=trial.suggest_categorical("max_bin", [127, 255, 511]),
        )
        scores, iters = [], []
        for k, (x_tr, y_tr, x_va, y_va) in prepared.items():
            dtr = lgb.Dataset(x_tr, label=y_tr, categorical_feature=cat_cols, free_raw_data=False)
            dva = lgb.Dataset(x_va, label=y_va, reference=dtr, free_raw_data=False)
            b = lgb.train(params, dtr, num_boost_round=6000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(150, verbose=False)])
            scores.append(roc_auc_score(y_va, b.predict(x_va, num_iteration=b.best_iteration)))
            iters.append(b.best_iteration)
        trial.set_user_attr("best_iters", iters)
        return float(np.mean(scores))

    t0 = time.time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=args.trials, timeout=args.timeout)

    print(f"[done] {len(study.trials)} trials in {time.time()-t0:.0f}s")
    for t in sorted(study.trials, key=lambda t: -(t.value or 0))[:7]:
        print(f"  trial {t.number}: {t.value:.6f}  iters={t.user_attrs.get('best_iters')}  {t.params}")

    out = dict(
        name=args.name, n_trials=len(study.trials), best_value=study.best_value,
        best_params=study.best_params, best_iters=study.best_trial.user_attrs.get("best_iters"),
        tune_folds=args.tune_folds, features=args.features, te_cols=args.te_cols,
        top_trials=[dict(number=t.number, value=t.value, params=t.params,
                         iters=t.user_attrs.get("best_iters"))
                    for t in sorted(study.trials, key=lambda t: -(t.value or 0))[:10]],
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    (C.LOGS / f"tune_{args.name}.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"[info] wrote logs/tune_{args.name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
