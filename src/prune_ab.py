#!/usr/bin/env python3
"""Feature-dilution A/B on our own 115-column matrix (inspired by public #750479).

Arms:
  A  all 115 columns
  B  drop the blocks the public ablation found harmful (om_*, route_*, dist_bin128 TE)
  C  minimal core: raw + delay basics + block aggregates + zeros + is_* + teacher proba/logit
"""

from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=250_000)
    ap.add_argument("--trees", type=int, default=500)
    args = ap.parse_args()

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    y = tr["satisfaction"].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    cols = [c for c in tr.columns if c not in ("id", "fold", "satisfaction")]
    X = tr[cols].copy()
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].cat.codes
    X = X.to_numpy(np.float32)
    idx_of = {c: i for i, c in enumerate(cols)}

    drop_b = [c for c in cols if c.startswith("om_") or c.startswith("route_") or "dist_bin128" in c]
    core = (["age", "flight_distance"] + [c for c in cols if c.startswith("delay")] +
            [c for c in cols if c.startswith("block_")] +
            [c for c in cols if c.startswith("zero") or c.startswith("is_")] +
            ["orig_proba", "orig_logit", "orig_te_flight_distance", "orig_te_class_travel", "orig_te_age"])
    core = list(dict.fromkeys([c for c in core if c in idx_of]))
    raw21 = ["age", "flight_distance", "inflight_wifi_service", "departure_arrival_time_convenient",
             "ease_of_online_booking", "gate_location", "food_and_drink", "online_boarding",
             "seat_comfort", "inflight_entertainment", "on_board_service", "leg_room_service",
             "baggage_handling", "checkin_service", "cleanliness", "gender", "customer_type",
             "type_of_travel", "class", "departure_delay_in_minutes", "arrival_delay_in_minutes"]
    core = list(dict.fromkeys(raw21 + core))
    arms = {"A_all": cols, "B_drop_harmful": [c for c in cols if c not in set(drop_b)], "C_core": core}

    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), min(args.rows, len(y)), replace=False)
    fk, yy = folds[idx], y[idx]
    P = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_data_in_leaf=150,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
             verbose=-1, num_threads=16, seed=0)
    for name, cs in arms.items():
        ids = [idx_of[c] for c in cs if c in idx_of]
        oof = np.full(len(idx), np.nan)
        for k in np.unique(fk):
            a, b = fk != k, fk == k
            m = lgb.train(P, lgb.Dataset(X[idx][a][:, ids], yy[a]), args.trees)
            oof[b] = m.predict(X[idx][b][:, ids])
        aucs = [roc_auc_score(yy[fk == k], oof[fk == k]) for k in np.unique(fk)]
        print(f"[{name:16s}] {len(ids):3d} cols | {np.round(aucs,5).tolist()} mean {np.mean(aucs):.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
