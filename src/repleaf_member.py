#!/usr/bin/env python3
"""5-fold RepLeafGBM (continuous PLR leaf model) member on our curated matrix.

Follows the public 0.96276 recipe (Masaya Kawamata / Gray Robertson method):
continuous leaf representations instead of constant leaves, which restores
gradient resolution in the extreme-probability tails where ranking errors
concentrate.

    python src/repleaf_member.py --name repleaf_v1 --n-est 60
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="repleaf_v1")
    ap.add_argument("--n-est", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--rows", type=int, default=0, help="subsample train rows (0 = all)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--emb-dim", type=int, default=128)
    ap.add_argument("--core", type=int, default=1, help="1 = use the ~63-column core subset (public recipe)")
    args = ap.parse_args()

    from repleafgbm import RepLeafClassifier

    tr = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
    te = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
    cols = [c for c in tr.columns if c not in ("id", "fold", "satisfaction")]
    if args.core:
        keep = ([c for c in cols if c in ("age", "flight_distance", "gender", "customer_type",
                                          "type_of_travel", "class", "departure_delay_in_minutes",
                                          "arrival_delay_in_minutes")]
                + [c for c in cols if c in ("inflight_wifi_service", "departure_arrival_time_convenient",
                                            "ease_of_online_booking", "gate_location", "food_and_drink",
                                            "online_boarding", "seat_comfort", "inflight_entertainment",
                                            "on_board_service", "leg_room_service", "baggage_handling",
                                            "checkin_service", "cleanliness")]
                + [c for c in cols if c.startswith(("route_", "orig_", "block_", "is_", "zero")) or c in
                   ("total_delay", "delay_diff", "max_delay", "log_dep_delay", "log_arr_delay", "any_delay",
                    "delay_gt_10", "delay_gt_60", "arrival_delay_missing")])
        cols = list(dict.fromkeys([c for c in keep if c in cols]))
    y = tr["satisfaction"].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    def mat(d):
        o = d[cols].copy()
        for c in o.columns:
            if str(o[c].dtype) == "category":
                o[c] = o[c].cat.codes
        return o.fillna(0.0).to_numpy(np.float32)

    X, Xt = mat(tr), mat(te)
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    oof = np.zeros(len(y))
    test = np.zeros(len(Xt))
    t0 = time.time()
    for k in sorted(np.unique(folds))[: args.folds]:
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        if args.rows and len(a) > args.rows:
            a = np.random.default_rng(k).choice(a, args.rows, replace=False)
        m = RepLeafClassifier(n_estimators=args.n_est, learning_rate=args.lr, num_leaves=args.leaves,
                              encoder="plr", max_leaf_emb_dim=args.emb_dim, leaf_model="embedded_linear",
                              leaf_gate_margin=0.01, random_state=42 + k, device=args.device)
        m.fit(X[a], y[a])
        oof[b] = m.predict_proba(X[b])[:, 1]
        test += m.predict_proba(Xt)[:, 1] / args.folds
        print(f"[fold {k}] AUC {roc_auc_score(y[b], oof[b]):.6f} ({time.time()-t0:.0f}s)", flush=True)

    mask = np.isin(folds, sorted(np.unique(folds))[: args.folds])
    fm = float(np.mean([roc_auc_score(y[folds == k], oof[folds == k]) for k in sorted(np.unique(folds))[: args.folds]]))
    print(f"[result] {args.name}: fold-mean OOF {fm:.6f} | pooled {roc_auc_score(y[mask], oof[mask]):.6f}")
    pd.DataFrame({"id": tr["id"], C.TARGET: oof, C.FOLD: folds}).to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, C.TARGET: rankdata(test) / len(test)}).to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    np.save(C.ROOT / "shared" / f"oof_{args.name}.npy", oof)
    np.save(C.ROOT / "shared" / f"test_{args.name}.npy", test)
    print(f"[write] oof/{args.name}_oof.csv + submissions/{args.name}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
