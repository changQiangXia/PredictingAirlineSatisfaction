#!/usr/bin/env python3
"""Recover the column the synthetic data dropped.

The original survey has 22 features; the competition data has 21. The missing
one is `Inflight service`, and it is worth **+0.000569 AUC** when predicting
satisfaction on the real rows (0.995136 -> 0.995705). Our teacher model has
always dropped it, so that information never reached any of our models.

The synthetic rows do not contain it, so we impute it from the other 21
features using a model trained on the real rows (OOF R2 0.62, 64% exact).
The imputed column is appended to external/orig_features_{train,test}.csv so
`run_cv.py --orig-features` picks it up.

Whether this helps is an empirical question: the synthetic labels may or may
not depend on a column the generator never emitted. The ablation in run_cv
answers it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import s6e10_common as C

ORIG_DIR = C.ROOT / "external" / "original"
COL = "inflight_service"


def original_frame() -> pd.DataFrame:
    tr = pd.read_csv(ORIG_DIR / "train.csv")
    te = pd.read_csv(ORIG_DIR / "test.csv")
    og = pd.concat([tr, te], ignore_index=True)
    og = og.drop(columns=[c for c in og.columns if str(c).startswith("Unnamed")], errors="ignore")
    og.columns = [C.slug(c) for c in og.columns]
    return og


def main() -> int:
    import lightgbm as lgb

    og = original_frame()
    ycol = og[COL].astype(float).to_numpy()
    Xo = og.drop(columns=[C.TARGET, "id", COL]).copy()
    cat_maps = {c: sorted(og[c].astype(str).unique()) for c in C.RAW_CATS}
    for c in C.RAW_CATS:
        Xo[c] = pd.Categorical(Xo[c].astype(str), categories=cat_maps[c]).codes.astype(float)
    Xo["arrival_delay_in_minutes"] = Xo["arrival_delay_in_minutes"].fillna(
        Xo["departure_delay_in_minutes"]
    )
    cols = list(Xo.columns)
    Xo = Xo.astype(float)

    params = dict(objective="regression", metric="l2", learning_rate=0.05, num_leaves=64,
                  min_child_samples=40, feature_fraction=0.8, bagging_fraction=0.85,
                  bagging_freq=1, verbose=-1, num_threads=10, seed=42)
    d = lgb.Dataset(Xo.to_numpy(), label=ycol)
    model = lgb.train(params, d, num_boost_round=900)

    train_raw, test_raw = C.load_raw()
    outs = {}
    for tag, frame, path in [("train", train_raw, C.ROOT / "external" / "orig_features_train.csv"),
                             ("test", test_raw, C.ROOT / "external" / "orig_features_test.csv")]:
        Z = frame[cols].copy()
        for c in C.RAW_CATS:
            Z[c] = pd.Categorical(Z[c].astype(str), categories=cat_maps[c]).codes.astype(float)
        Z["arrival_delay_in_minutes"] = Z["arrival_delay_in_minutes"].fillna(
            Z["departure_delay_in_minutes"]
        )
        pred = model.predict(Z.astype(float).to_numpy())
        base = pd.read_csv(path)
        base["inflight_service_imp"] = pred
        base["inflight_service_round"] = np.round(pred)
        base.to_csv(path, index=False)
        outs[tag] = pred
        print(f"  {tag}: imputed mean {pred.mean():.3f} sd {pred.std():.3f}")
    print("[done] appended inflight_service_imp / _round to orig_features_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
