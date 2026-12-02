#!/usr/bin/env python3
"""Build the feature matrix for our own RealMLP member.

Combines
  * v4 engineered features (delays, service blocks, segments, route profile)
  * external/orig_features_*.csv (original-data teacher logits + TE/counts)
  * NEW: original-data target mean per value of every column (om_*), the one
    feature family from goodpjw2008's View B we had not built

Writes nn_features_train.parquet / nn_features_test.parquet with a `fold`
column, so the trainer can reuse the frozen split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import s6e10_common as C

ORIG_DIR = C.ROOT / "external" / "original"
ORIG_TARGET_MAP = {"satisfied": 1, "neutral or dissatisfied": 0}


def original_frame() -> pd.DataFrame:
    tr = pd.read_csv(ORIG_DIR / "train.csv")
    te = pd.read_csv(ORIG_DIR / "test.csv")
    og = pd.concat([tr, te], ignore_index=True)
    og = og.drop(columns=[c for c in og.columns if str(c).startswith("Unnamed")], errors="ignore")
    og.columns = [C.slug(c) for c in og.columns]
    og = og.drop(columns=["inflight_service"], errors="ignore")
    og[C.TARGET] = og[C.TARGET].map(ORIG_TARGET_MAP).astype(np.int8)
    return og


def add_original_target_means(train_f, test_f, og):
    """satisfied rate per value of every column, computed on real rows only."""
    new_cols = []
    for c in train_f.columns:
        if c not in og.columns or c in (C.TARGET, C.FOLD, C.ID):
            continue
        mapping = og.groupby(c)[C.TARGET].mean()
        name = f"om_{c}"
        train_f[name] = train_f[c].map(mapping).astype(np.float32)
        test_f[name] = test_f[c].map(mapping).astype(np.float32)
        new_cols.append(name)
    # the (Type of Travel, Class, Customer Type) combination from the real rows
    combo = ["type_of_travel", "class", "customer_type"]
    if all(c in og.columns for c in combo):
        key_tr = og[combo].astype(str).agg("|".join, axis=1)
        m = og[C.TARGET].groupby(key_tr).mean()
        for frame in (train_f, test_f):
            k = frame[combo].astype(str).agg("|".join, axis=1)
            frame["om_travel_class_customer"] = k.map(m).astype(np.float32)
        new_cols.append("om_travel_class_customer")
    print(f"[info] added {len(new_cols)} original-target-mean features")
    return train_f, test_f, new_cols


def main() -> int:
    train_raw, test_raw = C.load_raw()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.ID, C.FOLD])
    train_raw = train_raw.merge(folds, on=C.ID, how="left")

    train_f, test_f, feature_cols = C.build_features(train_raw, test_raw, "v4")

    tr_o = pd.read_csv(C.ROOT / "external" / "orig_features_train.csv")
    te_o = pd.read_csv(C.ROOT / "external" / "orig_features_test.csv")
    orig_cols = [c for c in tr_o.columns if c != C.ID]
    train_f = train_f.merge(tr_o, on=C.ID, how="left")
    test_f = test_f.merge(te_o, on=C.ID, how="left")

    og = original_frame()
    train_f, test_f, om_cols = add_original_target_means(train_f, test_f, og)

    keep = [C.ID, C.FOLD, C.TARGET] + feature_cols + orig_cols + om_cols
    train_out = train_f[[c for c in keep if c in train_f.columns]]
    test_out = test_f[[c for c in keep if c in test_f.columns]]
    train_out.to_parquet(C.ROOT / "nn_features_train.parquet", index=False)
    test_out.to_parquet(C.ROOT / "nn_features_test.parquet", index=False)
    print(f"[info] train {train_out.shape} test {test_out.shape} -> nn_features_*.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
