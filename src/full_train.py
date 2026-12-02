#!/usr/bin/env python3
"""Final refit on 100% of the training data, averaged over seeds.

Playground S6E2's winning recipe: after CV selects the configuration, refit on
all rows with n_estimators = 1.25 x the CV-optimal mean, averaged over several
seeds. Each fold model in the CV ensemble only saw 80% of the data, so this
uses 25% more rows.

Caveat: a full-data refit has no out-of-fold score, so it cannot be validated
the way the CV models were. It is offered as a hedge, not as a CV-verified best.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--features", default="v4")
    ap.add_argument("--te-cols", nargs="*", default=["flight_distance"])
    ap.add_argument("--rounds-mult", type=float, default=1.25)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 7, 202])
    ap.add_argument("--frac", type=float, default=1.0, help="row fraction (1.0 = all)")
    args = ap.parse_args()

    import lightgbm as lgb

    train_raw, test_raw = C.load_raw()
    train_f, test_f, feature_cols = C.build_features(train_raw, test_raw, args.features)

    tr_o = pd.read_csv(C.ROOT / "external" / "orig_features_train.csv")
    te_o = pd.read_csv(C.ROOT / "external" / "orig_features_test.csv")
    orig_cols = [c for c in tr_o.columns if c != C.ID]
    train_f = train_f.merge(tr_o, on=C.ID, how="left")
    test_f = test_f.merge(te_o, on=C.ID, how="left")
    feature_cols = feature_cols + orig_cols

    y = train_f[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    cat_cols = [c for c in feature_cols if str(train_f[c].dtype) == "category"]
    source_cols = feature_cols + [c for c in args.te_cols if c not in feature_cols
                                  and c in train_f.columns]
    te_cols = [c for c in args.te_cols if c in feature_cols]

    if args.frac < 1.0:
        rs = np.random.RandomState(0)
        keep = rs.choice(len(train_f), int(len(train_f) * args.frac), replace=False)
        train_f = train_f.iloc[keep].reset_index(drop=True)
        y = y[keep]
        print(f"[info] using {args.frac:.0%} of rows: {len(train_f)}")

    # Same inner-OOF target encoding the CV models were trained with, so the
    # refit sees the same feature semantics; test gets the full-fit encoding.
    x_tr = train_f[source_cols].copy()
    x_te = test_f[source_cols].copy()
    dummy_valid = x_tr.iloc[:1].copy()  # valid output is unused here
    x_tr, _, x_te, te_new = C.add_te_columns(
        x_tr, dummy_valid, x_te, te_cols, y, smoothing=20.0
    )
    keep = feature_cols + te_new
    x_tr, x_te = x_tr[keep], x_te[keep]

    # CV-optimal round counts from lgbm_v4_reg (best regularised config)
    log = json.loads((C.LOGS / "lgbm_v4_reg.json").read_text())
    n_rounds = int(np.mean(log["best_iters"]) * args.rounds_mult)
    print(f"[info] CV best_iters={log['best_iters']} -> refit rounds={n_rounds}")

    params = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=64,
                  max_depth=6, min_child_samples=200, feature_fraction=0.4,
                  bagging_fraction=0.85, bagging_freq=1, lambda_l2=20.0,
                  verbose=-1, num_threads=10)

    dall = lgb.Dataset(x_tr, label=y, categorical_feature=cat_cols)
    preds = []
    for s in args.seeds:
        p = dict(params, seed=s, bagging_seed=s + 1, feature_fraction_seed=s + 2)
        m = lgb.train(p, dall, num_boost_round=n_rounds)
        preds.append(m.predict(x_te))
    pred = np.mean(preds, axis=0)

    ids = test_f[C.ID].to_numpy()
    out = C.SUBMISSIONS / f"{args.name}.csv"
    pd.DataFrame({C.ID: ids, C.TARGET: pred}).to_csv(out, index=False)
    print(f"[info] wrote {out} ({len(preds)} seeds averaged)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
