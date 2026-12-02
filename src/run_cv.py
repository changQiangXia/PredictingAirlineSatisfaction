#!/usr/bin/env python3
"""Train one model family with fixed folds and emit OOF + test predictions.

Every experiment goes through this script so the comparison surface (folds,
metric implementation, feature code path) is identical across runs.

Example:
    python3 src/run_cv.py --model lgbm --features v1 --name lgbm_v1
    python3 src/run_cv.py --model lgbm --features v1 --name lgbm_v1_te \
        --te-cols flight_distance dist_mod_100
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import s6e10_common as C


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p.astype(np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def ensure_folds(train: pd.DataFrame, n_splits: int, seed: int, fold_file: str = "train_folds.csv") -> pd.DataFrame:
    path = C.INPUT / fold_file
    if path.exists():
        folds = pd.read_csv(path, usecols=[C.ID, C.FOLD])
        if len(folds) == len(train) and (folds[C.ID].to_numpy() == train[C.ID].to_numpy()).all():
            return train.merge(folds, on=C.ID, how="left")
        print(f"[warn] {path} does not match the current train.csv; regenerating folds")

    y = train[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    fold = np.full(len(train), -1, dtype=np.int16)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        fold[va] = k
    out = train[[C.ID]].copy()
    out[C.FOLD] = fold
    out.to_csv(path, index=False)
    print(f"[info] wrote {path}")
    return train.merge(out, on=C.ID, how="left")


def model_params(model: str, seed: int, n_threads: int) -> dict:
    if model == "lgbm":
        return dict(
            objective="binary",
            metric="auc",
            learning_rate=0.03,
            num_leaves=96,
            min_child_samples=80,
            feature_fraction=0.75,
            bagging_fraction=0.85,
            bagging_freq=1,
            lambda_l1=0.0,
            lambda_l2=1.0,
            max_bin=255,
            verbose=-1,
            num_threads=n_threads,
            seed=seed,
        )
    if model == "xgb":
        return dict(
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            eta=0.03,
            max_depth=8,
            min_child_weight=20,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_lambda=1.0,
            nthread=n_threads,
            seed=seed,
        )
    if model == "cat":
        return dict(
            loss_function="Logloss",
            eval_metric="AUC",
            learning_rate=0.05,
            depth=8,
            l2_leaf_reg=3.0,
            random_seed=seed,
            thread_count=n_threads,
            verbose=False,
            allow_writing_files=False,
        )
    if model == "hgb":
        # sklearn's histogram GBDT: no extra dependency, useful as an
        # independent implementation for baselines and ensemble diversity.
        return dict(
            learning_rate=0.06,
            max_leaf_nodes=64,
            min_samples_leaf=80,
            l2_regularization=1.0,
            max_bins=255,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=40,
            random_state=seed,
        )
    # --- non-tree / bagged families -------------------------------------
    # Playground S3E23's 117-vote recipe: an ensemble needs at least one
    # non-tree member; HGB+RF+Nystrom-LR beat every single model there.
    if model == "et":
        return dict(n_estimators=300, max_features=0.5, min_samples_leaf=4,
                    n_jobs=n_threads, random_state=seed)
    if model == "rf":
        return dict(n_estimators=300, max_features=0.35, min_samples_leaf=4,
                    n_jobs=n_threads, random_state=seed)
    if model == "lr":
        return dict(C=0.1, max_iter=2000, solver="lbfgs", n_jobs=n_threads)
    if model == "nyslr":
        return dict(C=0.1, max_iter=2000, n_components=800, gamma=0.05, seed=seed)
    if model == "knn":
        return dict(n_neighbors=60, max_samples=0.02, n_estimators=12,
                    n_jobs=n_threads, seed=seed)
    raise ValueError(model)


def fit_fold(model: str, params: dict, x_tr, y_tr, x_va, y_va, x_te, cat_cols, rounds: int, esr: int,
             w_tr=None, base=None):
    """Fit one fold and return (valid_pred, test_pred, best_iteration, elapsed)."""
    t0 = time.time()
    best_iter = None

    if model == "lgbm":
        import lightgbm as lgb

        # Boosting over residuals: the baseline's log-odds become the init_score,
        # so the booster only models what the baseline got wrong. Playground
        # S4E10's winner took +0.00025..+0.00054 per model this way.
        init_tr = init_va = init_te = None
        if base is not None:
            init_tr, init_va, init_te = (_logit(b) for b in base)
        dtr = lgb.Dataset(x_tr, label=y_tr, weight=w_tr, init_score=init_tr,
                          categorical_feature=cat_cols, free_raw_data=False)
        dva = lgb.Dataset(x_va, label=y_va, reference=dtr, init_score=init_va,
                          free_raw_data=False)
        booster = lgb.train(
            params,
            dtr,
            num_boost_round=rounds,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(esr, verbose=False)],
        )
        best_iter = booster.best_iteration
        raw_va = booster.predict(x_va, num_iteration=best_iter, raw_score=True)
        raw_te = booster.predict(x_te, num_iteration=best_iter, raw_score=True)
        va_pred = _sigmoid(raw_va + init_va if init_va is not None else raw_va)
        te_pred = _sigmoid(raw_te + init_te if init_te is not None else raw_te)

    elif model == "xgb":
        import xgboost as xgb

        dtr = xgb.DMatrix(x_tr, label=y_tr, weight=w_tr, enable_categorical=True)
        dva = xgb.DMatrix(x_va, label=y_va, enable_categorical=True)
        dte = xgb.DMatrix(x_te, enable_categorical=True)
        booster = xgb.train(params, dtr, num_boost_round=rounds, evals=[(dva, "valid")],
                            early_stopping_rounds=esr, verbose_eval=False)
        best_iter = booster.best_iteration
        rng = (0, best_iter + 1)
        va_pred = booster.predict(dva, iteration_range=rng)
        te_pred = booster.predict(dte, iteration_range=rng)

    elif model == "cat":
        from catboost import CatBoostClassifier, Pool

        init_tr = init_va = init_te = None
        if base is not None:
            # S5E10-1st recipe: use the strong baseline as CatBoost's offset and
            # only boost the residual (baseline must be passed to every Pool)
            init_tr, init_va, init_te = (_logit(b) for b in base)
        tr_pool = Pool(x_tr, y_tr, weight=w_tr, cat_features=cat_cols, baseline=init_tr)
        va_pool = Pool(x_va, y_va, cat_features=cat_cols, baseline=init_va)
        te_pool = Pool(x_te, cat_features=cat_cols, baseline=init_te)
        clf = CatBoostClassifier(iterations=rounds, early_stopping_rounds=esr, **params)
        clf.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        best_iter = int(clf.get_best_iteration())
        va_pred = clf.predict_proba(va_pool)[:, 1]
        te_pred = clf.predict_proba(te_pool)[:, 1]

    elif model == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        # HGB needs categorical columns as non-negative integer codes.
        x_tr, x_va, x_te = (f.copy() for f in (x_tr, x_va, x_te))
        for c in cat_cols:
            for f in (x_tr, x_va, x_te):
                f[c] = f[c].cat.codes.astype(np.int32)
        cat_mask = np.array([c in cat_cols for c in x_tr.columns])
        clf = HistGradientBoostingClassifier(
            max_iter=rounds, categorical_features=cat_mask, **params
        )
        clf.fit(x_tr, y_tr, sample_weight=w_tr)
        best_iter = int(clf.n_iter_)
        va_pred = clf.predict_proba(x_va)[:, 1]
        te_pred = clf.predict_proba(x_te)[:, 1]

    elif model in ("et", "rf", "lr", "nyslr", "knn"):
        # sklearn families need numeric input: codes for categoricals, median
        # imputation, and (for the linear / kernel / distance models) scaling.
        from sklearn.preprocessing import StandardScaler

        x_tr, x_va, x_te = (f.copy() for f in (x_tr, x_va, x_te))
        for c in cat_cols:
            for f in (x_tr, x_va, x_te):
                f[c] = f[c].cat.codes.astype(np.float64)
        med = x_tr.median(numeric_only=True)
        for f in (x_tr, x_va, x_te):
            f.fillna(med, inplace=True)

        if model in ("lr", "nyslr", "knn"):
            sc = StandardScaler()
            x_tr = pd.DataFrame(sc.fit_transform(x_tr), columns=x_tr.columns)
            x_va = pd.DataFrame(sc.transform(x_va), columns=x_va.columns)
            x_te = pd.DataFrame(sc.transform(x_te), columns=x_te.columns)

        if model == "et":
            from sklearn.ensemble import ExtraTreesClassifier

            clf = ExtraTreesClassifier(**params)
        elif model == "rf":
            from sklearn.ensemble import RandomForestClassifier

            clf = RandomForestClassifier(**params)
        elif model == "lr":
            from sklearn.linear_model import LogisticRegression

            clf = LogisticRegression(**params)
        elif model == "nyslr":
            from sklearn.kernel_approximation import Nystroem
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline

            clf = make_pipeline(
                Nystroem(kernel="rbf", gamma=params["gamma"],
                         n_components=params["n_components"], random_state=params["seed"]),
                LogisticRegression(C=params["C"], max_iter=params["max_iter"]),
            )
        else:  # knn
            from sklearn.ensemble import BaggingClassifier
            from sklearn.neighbors import KNeighborsClassifier

            clf = BaggingClassifier(
                estimator=KNeighborsClassifier(n_neighbors=params["n_neighbors"],
                                               weights="distance", n_jobs=1),
                n_estimators=params["n_estimators"], max_samples=params["max_samples"],
                n_jobs=params["n_jobs"], random_state=params["seed"],
            )
        clf.fit(x_tr, y_tr)
        best_iter = None
        va_pred = clf.predict_proba(x_va)[:, 1]
        te_pred = clf.predict_proba(x_te)[:, 1]
    else:
        raise ValueError(model)

    return va_pred, te_pred, best_iter, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["lgbm", "xgb", "cat", "hgb", "et", "rf", "lr", "nyslr", "knn"])
    ap.add_argument("--features", default="v1", choices=sorted(C.FEATURE_SETS))
    ap.add_argument("--name", required=True, help="run id used for all output files")
    ap.add_argument("--te-cols", nargs="*", default=[], help="raw columns to target-encode (cross-fitted)")
    ap.add_argument("--te-smoothing", type=float, default=20.0)
    ap.add_argument("--orig-features", action="store_true",
                    help="merge external/orig_features_{train,test}.csv (built by add_original_features.py)")
    ap.add_argument("--aux-features", action="store_true",
                    help="merge external/aux_features_{train,test}.csv (auxiliary-task features)")
    ap.add_argument("--auxev-features", action="store_true",
                    help="merge external/aux_ev_features_{train,test}.csv (public rating-expected-value features)")
    ap.add_argument("--pseudo-prefix", default=None,
                    help="add fold-safe pseudo-labelled test rows: external/<prefix><k>.csv per fold")
    ap.add_argument("--pseudo-weight", type=float, default=1.0)
    ap.add_argument("--cat-gpu", action="store_true",
                    help="run CatBoost with task_type='GPU' (much faster with many categorical columns)")
    ap.add_argument("--add-orig-rows", type=float, default=0.0,
                    help="append the real dataset rows to every training fold with this weight")
    ap.add_argument("--init-from", default=None,
                    help="run name whose OOF/test predictions are used as the LightGBM "
                         "init_score baseline (boosting over residuals)")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--fold-file", default="train_folds.csv", help="fold csv under input/")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=6000)
    ap.add_argument("--early-stopping", type=int, default=200)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--max-folds", type=int, default=0, help="debug: stop after N folds (0 = all)")
    ap.add_argument("--lr", type=float, default=None, help="LightGBM learning_rate override")
    ap.add_argument("--leaves", type=int, default=None, help="LightGBM num_leaves override")
    ap.add_argument("--max-depth", type=int, default=None, help="LightGBM max_depth override")
    ap.add_argument("--feature-fraction", type=float, default=None)
    ap.add_argument("--min-child-samples", type=int, default=None)
    ap.add_argument("--l2", type=float, default=None)
    ap.add_argument("--param", nargs="*", default=[],
                    help="model param overrides key=value (value parsed as JSON when possible)")
    args = ap.parse_args()

    for d in (C.OOF, C.SUBMISSIONS, C.LOGS, C.MODELS, C.INPUT):
        d.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw = C.load_raw()
    train = ensure_folds(train_raw, args.n_splits, args.seed, args.fold_file)
    train_f, test_f, feature_cols = C.build_features(train, test_raw, args.features)

    if args.orig_features:
        tr_o = pd.read_csv(C.ROOT / "external" / "orig_features_train.csv")
        te_o = pd.read_csv(C.ROOT / "external" / "orig_features_test.csv")
        orig_cols = [c for c in tr_o.columns if c != C.ID]
        train_f = train_f.merge(tr_o, on=C.ID, how="left")
        test_f = test_f.merge(te_o, on=C.ID, how="left")
        feature_cols = feature_cols + orig_cols
        print(f"[info] merged {len(orig_cols)} original-dataset features")

    if args.aux_features:
        tr_a = pd.read_csv(C.ROOT / "external" / "aux_features_train.csv")
        te_a = pd.read_csv(C.ROOT / "external" / "aux_features_test.csv")
        aux_cols = [c for c in tr_a.columns if c != C.ID]
        train_f = train_f.merge(tr_a, on=C.ID, how="left")
        test_f = test_f.merge(te_a, on=C.ID, how="left")
        feature_cols = feature_cols + aux_cols
        print(f"[info] merged {len(aux_cols)} auxiliary-task features")

    if args.auxev_features:
        tr_e = pd.read_csv(C.ROOT / "external" / "aux_ev_features_train.csv")
        te_e = pd.read_csv(C.ROOT / "external" / "aux_ev_features_test.csv")
        ev_cols = [c for c in tr_e.columns if c != C.ID]
        train_f = train_f.merge(tr_e, on=C.ID, how="left")
        test_f = test_f.merge(te_e, on=C.ID, how="left")
        feature_cols = feature_cols + ev_cols
        print(f"[info] merged {len(ev_cols)} aux_ev features")
    y = train_f[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = train_f[C.FOLD].to_numpy()
    ids = test_f[C.ID].to_numpy()

    cat_cols = [c for c in feature_cols if str(train_f[c].dtype) == "category"]
    te_cols = [c for c in args.te_cols if c in feature_cols]
    missing_te = [c for c in args.te_cols if c not in train_f.columns]
    if missing_te:
        print(f"[warn] ignoring unknown --te-cols (not present in feature frame): {missing_te}")
    te_source_cols = feature_cols + [
        c for c in args.te_cols if c not in feature_cols and c in train_f.columns
    ]

    print(f"[info] run={args.name} model={args.model} features={args.features} "
          f"rows={len(train_f)} cols={len(feature_cols)} cat={len(cat_cols)} "
          f"te={te_cols} te_from={[c for c in args.te_cols if c not in feature_cols]}")

    ORIG_X = ORIG_Y = None
    if args.add_orig_rows > 0:
        rows_path = C.ROOT / "external" / "orig_rows.csv"
        if not rows_path.exists():
            raise SystemExit(f"{rows_path} missing; run src/add_original_features.py first")
        d = pd.read_csv(rows_path)
        ORIG_Y = d[C.TARGET].astype(int).to_numpy()
        d = d.drop(columns=[C.TARGET])
        align_cols = feature_cols + [f"te_{c}" for c in te_cols]
        o = pd.DataFrame(index=d.index)
        for c in align_cols:
            o[c] = d[c].to_numpy() if c in d.columns else np.nan
        for c in C.ALL_CATS:
            if c in o.columns:
                o[c] = pd.Categorical(o[c].astype(str), categories=train_f[c].cat.categories)
        ORIG_X = o
        print(f"[info] will append {len(ORIG_X)} real rows to each training fold "
              f"(weight={args.add_orig_rows})")

    BASE_OOF = BASE_TEST = None
    if args.init_from:
        b_oof = pd.read_csv(C.OOF / f"{args.init_from}_oof.csv")
        b_sub = pd.read_csv(C.SUBMISSIONS / f"{args.init_from}.csv")
        m = train_f[[C.ID]].merge(b_oof[[C.ID, C.TARGET]], on=C.ID, how="left")
        BASE_OOF = m[C.TARGET].to_numpy(dtype=np.float64)
        m2 = test_f[[C.ID]].merge(b_sub[[C.ID, C.TARGET]], on=C.ID, how="left")
        BASE_TEST = m2[C.TARGET].to_numpy(dtype=np.float64)
        if np.isnan(BASE_OOF).any() or np.isnan(BASE_TEST).any():
            raise SystemExit(f"baseline '{args.init_from}' does not cover all rows")
        # rank-space blends need squashing before they become a log-odds offset
        BASE_OOF = np.clip(BASE_OOF, 1e-3, 1 - 1e-3)
        BASE_TEST = np.clip(BASE_TEST, 1e-3, 1 - 1e-3)
        print(f"[info] init_score baseline <- '{args.init_from}' "
              f"(logit range {np.log(BASE_OOF.min()/(1-BASE_OOF.min())):.2f} .. "
              f"{np.log(BASE_OOF.max()/(1-BASE_OOF.max())):.2f})")

    oof = np.zeros(len(train_f), dtype=np.float64)
    test_pred = np.zeros(len(test_f), dtype=np.float64)
    fold_scores, best_iters, fold_times = [], [], []
    params = model_params(args.model, args.seed, args.threads)
    if args.model == "lgbm":
        for key, val in [("learning_rate", args.lr), ("num_leaves", args.leaves),
                         ("max_depth", args.max_depth),
                         ("feature_fraction", args.feature_fraction),
                         ("min_child_samples", args.min_child_samples),
                         ("lambda_l2", args.l2)]:
            if val is not None:
                params[key] = val
    if args.model == "cat" and args.cat_gpu:
        params.pop("thread_count", None)
        params.update({"task_type": "GPU", "devices": "0", "border_count": 128})
        print("[info] CatBoost on GPU (task_type=GPU)")
    for kv in args.param:
        key, _, raw = kv.partition("=")
        if not raw:
            raise SystemExit(f"--param needs key=value, got '{kv}'")
        try:
            params[key] = json.loads(raw)
        except json.JSONDecodeError:
            params[key] = raw
    if args.param:
        print(f"[info] param overrides: {[kv for kv in args.param]}")

    n_folds = int(folds.max()) + 1
    if args.max_folds:
        n_folds = min(n_folds, args.max_folds)

    for k in range(n_folds):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        x_tr = train_f.iloc[tr_idx][te_source_cols].copy()
        x_va = train_f.iloc[va_idx][te_source_cols].copy()
        x_te = test_f[te_source_cols].copy()

        if te_cols:
            x_tr, x_va, x_te, te_new = C.add_te_columns(
                x_tr, x_va, x_te, te_cols, y[tr_idx], smoothing=args.te_smoothing
            )
            keep = feature_cols + te_new
            x_tr, x_va, x_te = x_tr[keep], x_va[keep], x_te[keep]
        else:
            keep = feature_cols
            x_tr, x_va, x_te = x_tr[feature_cols], x_va[feature_cols], x_te[feature_cols]

        y_tr, w_tr = y[tr_idx], None
        if args.add_orig_rows > 0:
            x_tr = pd.concat([x_tr, ORIG_X[keep]], ignore_index=True)
            y_tr = np.concatenate([y[tr_idx], ORIG_Y])
            w_tr = np.concatenate([np.ones(len(tr_idx)), np.full(len(ORIG_Y), args.add_orig_rows)])

        if args.pseudo_prefix:
            # fold-safe pseudo-labelled test rows from a teacher that never saw fold k
            pp = pd.read_csv(C.ROOT / "external" / f"{args.pseudo_prefix}{k}.csv")
            id_pos = pd.Series(np.arange(len(x_te)), index=test_f[C.ID].to_numpy())
            pos = id_pos.loc[pp[C.ID].to_numpy()].to_numpy()
            x_tr = pd.concat([x_tr, x_te.iloc[pos]], ignore_index=True)
            y_tr = np.concatenate([y_tr, pp[C.TARGET].to_numpy().astype(int)])
            if w_tr is None:
                w_tr = np.concatenate([np.ones(len(tr_idx)), np.full(len(pos), args.pseudo_weight)])
            else:
                w_tr = np.concatenate([w_tr, np.full(len(pos), args.pseudo_weight)])
            print(f"   [pseudo] +{len(pos)} test rows from {args.pseudo_prefix}{k}", flush=True)

        va_pred, te_pred, best_iter, elapsed = fit_fold(
            args.model, params, x_tr, y_tr, x_va, y[va_idx], x_te,
            cat_cols, args.rounds, args.early_stopping, w_tr=w_tr,
            base=None if BASE_OOF is None else
            (BASE_OOF[tr_idx], BASE_OOF[va_idx], BASE_TEST),
        )
        oof[va_idx] = va_pred
        test_pred += te_pred / n_folds
        score = roc_auc_score(y[va_idx], va_pred)
        fold_scores.append(score)
        best_iters.append(best_iter)
        fold_times.append(round(elapsed, 1))
        print(f"[fold {k}] auc={score:.6f} best_iter={best_iter} {elapsed:.0f}s", flush=True)

    scored = folds < n_folds
    oof_auc = roc_auc_score(y[scored], oof[scored])
    print(f"[result] OOF AUC={oof_auc:.6f}  folds={[round(s,6) for s in fold_scores]} "
          f"mean={np.mean(fold_scores):.6f} std={np.std(fold_scores):.6f}")

    pd.DataFrame({C.ID: train_f[C.ID].to_numpy(), C.TARGET: oof, C.FOLD: folds}).to_csv(
        C.OOF / f"{args.name}_oof.csv", index=False
    )
    pd.DataFrame({C.ID: ids, C.TARGET: test_pred}).to_csv(
        C.SUBMISSIONS / f"{args.name}.csv", index=False
    )
    pd.DataFrame({C.ID: ids, C.TARGET: test_pred}).to_csv(C.OOF / f"{args.name}_test.csv", index=False)
    np.save(C.OOF / f"{args.name}_test.npy", test_pred)

    log = dict(
        name=args.name, model=args.model, features=args.features, te_cols=te_cols,
        n_splits=args.n_splits, seed=args.seed, oof_auc=oof_auc,
        fold_scores=fold_scores, fold_mean=float(np.mean(fold_scores)),
        fold_std=float(np.std(fold_scores)), best_iters=best_iters,
        fold_seconds=fold_times, n_features=len(feature_cols),
        n_categorical=len(cat_cols), params=params,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(log, indent=2, default=str))
    print(f"[info] wrote submissions/{args.name}.csv and logs/{args.name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
