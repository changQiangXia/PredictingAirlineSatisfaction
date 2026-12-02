#!/usr/bin/env python3
"""Write external/orig_rows.csv: the real rows, ready to append to training.

Each real row gets its own honest out-of-fold teacher score. Using the
in-sample teacher score instead would let the model learn "orig_proba is
perfect" from the real rows and then over-trust it on synthetic rows.

Run this after src/add_original_features.py (it reuses the same feature code).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import s6e10_common as C
from add_original_features import ORIG_DIR, ORIG_TARGET_MAP, OUT_ROWS


def main() -> int:
    import lightgbm as lgb

    raw = pd.read_csv(ORIG_DIR / "train.csv")
    raw = raw.drop(columns=[c for c in raw.columns if str(c).startswith("Unnamed")], errors="ignore")
    raw.columns = [C.slug(c) for c in raw.columns]
    y = raw.pop(C.TARGET).map(ORIG_TARGET_MAP).astype(np.int8).to_numpy()
    raw = raw.drop(columns=["inflight_service", "id"], errors="ignore")
    x = C.FEATURE_SETS["v1"](raw)
    for c in C.ALL_CATS:
        if c in x.columns:
            x[c] = pd.Categorical(x[c].astype(str))

    cat_cols = [c for c in x.columns if str(x[c].dtype) == "category"]
    params = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=64,
                  min_child_samples=40, feature_fraction=0.8, bagging_fraction=0.85,
                  bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=10, seed=42)

    oof = np.zeros(len(x))
    iters = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr_idx, va_idx in skf.split(np.zeros(len(x)), y):
        dtr = lgb.Dataset(x.iloc[tr_idx], label=y[tr_idx], categorical_feature=cat_cols)
        dva = lgb.Dataset(x.iloc[va_idx], label=y[va_idx], reference=dtr)
        b = lgb.train(params, dtr, num_boost_round=6000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        iters.append(b.best_iteration)
        oof[va_idx] = b.predict(x.iloc[va_idx], num_iteration=b.best_iteration)

    print(f"[info] real-data teacher OOF AUC = {roc_auc_score(y, oof):.6f} "
          f"(rounds {iters}, mean {int(np.mean(iters))})")

    eps = 1e-6
    out = x.reset_index(drop=True)
    pc = np.clip(oof, eps, 1 - eps)
    out["orig_proba"] = oof
    out["orig_logit"] = np.log(pc / (1 - pc))
    out[C.TARGET] = y
    out.to_csv(OUT_ROWS, index=False)
    print(f"[info] wrote {OUT_ROWS} {out.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
