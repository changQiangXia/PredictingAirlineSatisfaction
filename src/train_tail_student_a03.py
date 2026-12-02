#!/usr/bin/env python3
"""Train a tail-focused XGBoost student from a03 pseudo-labels.

Only the extreme test ranks are used as hard pseudo-labels.  OOF remains on the
real training labels, so this can be compared with existing members honestly.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="a03_tail_student")
    ap.add_argument(
        "--train-features",
        default="nn_features_train.parquet",
    )
    ap.add_argument(
        "--test-features",
        default="nn_features_test.parquet",
    )
    ap.add_argument("--folds", nargs="*", type=int, default=[0])
    ap.add_argument("--tail", type=float, default=0.05)
    ap.add_argument("--pseudo-low", type=float, default=None)
    ap.add_argument("--pseudo-high", type=float, default=None)
    ap.add_argument("--pseudo-weight", type=float, default=0.10)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--min-child-weight", type=float, default=100.0)
    ap.add_argument("--colsample", type=float, default=0.30)
    ap.add_argument("--features", choices=["all", "no_om", "core", "raw"], default="all")
    ap.add_argument(
        "--segment",
        choices=["all", "loyal"],
        default="all",
        help="restrict real training rows and pseudo-labelled test tails to selected segments",
    )
    ap.add_argument("--train-disag-quantile", type=float, default=0.0,
                    help="train only rows above this famBag7-vs-clean disagreement quantile")
    ap.add_argument("--teacher-file", default="newpub/endgame225/a03_X_dir175.csv")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument(
        "--stress-features",
        action="store_true",
        help="add delay-per-distance operational stress columns",
    )
    ap.add_argument(
        "--soft-pseudo",
        action="store_true",
        help="use the teacher rank percentile instead of hard 0/1 pseudo labels",
    )
    ap.add_argument(
        "--noise-quantile",
        type=float,
        default=0.0,
        help="denoise extreme teacher conflicts above this two-sided quantile",
    )
    ap.add_argument(
        "--noise-teacher",
        default="oof/fam_clean_negstu_seedavg5_oof.csv",
        help="OOF vector used only to identify training-label conflicts",
    )
    ap.add_argument(
        "--noise-mode",
        choices=["down", "flip"],
        default="down",
    )
    ap.add_argument("--noise-down-weight", type=float, default=0.1)
    args = ap.parse_args()

    import xgboost as xgb

    tr = pd.read_parquet(C.ROOT / args.train_features)
    te = pd.read_parquet(C.ROOT / args.test_features)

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

    if args.stress_features:
        tr = add_stress(tr)
        te = add_stress(te)
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    noise_rank = None
    if args.noise_quantile > 0.0:
        noise_values = (
            pd.read_csv(C.ROOT / args.noise_teacher)
            .set_index(C.ID)[C.TARGET]
            .reindex(tr[C.ID])
            .to_numpy(np.float64)
        )
        if not np.isfinite(noise_values).all():
            raise ValueError("Noise teacher is missing training IDs")
        noise_rank = rankdata(noise_values) / len(noise_values)
        print(
            f"[info] teacher-conflict denoise q={args.noise_quantile:.3f} "
            f"mode={args.noise_mode}",
            flush=True,
        )
    cols = [c for c in te.columns if c not in (C.ID, C.FOLD, C.TARGET)]
    raw = C.RATINGS + [
        "age", "flight_distance", "departure_delay_in_minutes",
        "arrival_delay_in_minutes",
    ] + C.RAW_CATS
    core_extra = [
        "orig_proba", "orig_logit", "origb_proba", "origb_logit",
        "orig_te_flight_distance", "orig_cnt_flight_distance",
        "orig_te_class_travel", "orig_cnt_class_travel",
        "orig_te_age", "orig_cnt_age", "orig_te_dist_bin128",
        "orig_cnt_dist_bin128", "fd_count", "fd_count_log",
        "fd_rating_mean_mean", "fd_online_boarding_mean",
        "fd_inflight_wifi_service_mean", "fd_business_share",
        "route_count", "route_count_log", "route_rating_mean_mean",
        "route_online_boarding_mean", "route_inflight_wifi_service_mean",
        "route_business_share",
    ]
    if args.features == "no_om":
        cols = [c for c in cols if not c.startswith("om_")]
    elif args.features == "core":
        cols = [c for c in raw + core_extra if c in cols]
    elif args.features == "raw":
        cols = [c for c in raw if c in cols]

    def matrix(df: pd.DataFrame) -> np.ndarray:
        out = df[cols].copy()
        for c in out.columns:
            if str(out[c].dtype) == "category":
                out[c] = out[c].cat.codes
        return out.fillna(0.0).to_numpy(np.float32)

    X, Xt = matrix(tr), matrix(te)
    teacher_path = C.ROOT / args.teacher_file
    def loyal_mask(frame: pd.DataFrame) -> np.ndarray:
        first = (
            frame["class"].astype(str).str.lower().eq("business")
            & frame["type_of_travel"].astype(str).str.lower().eq("business travel")
            & frame["customer_type"].astype(str).str.lower().eq("loyal customer")
        )
        second = (
            frame["class"].astype(str).str.lower().eq("eco")
            & frame["type_of_travel"].astype(str).str.lower().eq("personal travel")
            & frame["customer_type"].astype(str).str.lower().eq("loyal customer")
        )
        return (first | second).to_numpy()

    train_segment = (
        loyal_mask(tr) if args.segment == "loyal" else np.ones(len(tr), dtype=bool)
    )
    test_segment = (
        loyal_mask(te) if args.segment == "loyal" else np.ones(len(te), dtype=bool)
    )

    anchor = pd.read_csv(teacher_path)[C.TARGET].to_numpy()
    print(f"[info] teacher={teacher_path}", flush=True)
    anchor_rank = (rankdata(anchor) - 0.5) / len(anchor)
    if args.pseudo_low is not None or args.pseudo_high is not None:
        if args.pseudo_low is None or args.pseudo_high is None:
            ap.error("--pseudo-low and --pseudo-high must be provided together")
        if not 0.0 <= args.pseudo_low < args.pseudo_high <= 1.0:
            ap.error("pseudo band must satisfy 0 <= low < high <= 1")
        tail_mask = (anchor_rank >= args.pseudo_low) & (anchor_rank <= args.pseudo_high)
        print(
            f"[info] middle pseudo band=[{args.pseudo_low:.2f}, {args.pseudo_high:.2f}]",
            flush=True,
        )
    else:
        tail_mask = (anchor_rank <= args.tail) | (anchor_rank >= 1.0 - args.tail)
    tail_mask &= test_segment
    pseudo = anchor_rank.astype(np.float64) if args.soft_pseudo else (anchor_rank >= 0.5).astype(int)
    print(f"[info] X={X.shape} Xt={Xt.shape} pseudo={tail_mask.sum():,}", flush=True)
    train_keep = None
    if args.train_disag_quantile > 0:
        clean_dir = C.ROOT / "pubdl" / "dariushafshar__s6e10-247-public-oofs-one-stack-lb-0-96187"
        fam = pd.read_csv(C.OOF / "famBag7_oof.csv").set_index(C.ID)[C.TARGET].reindex(tr[C.ID]).to_numpy()
        clean = np.load(clean_dir / "stack_oof.npy")
        disagreement = np.abs(rankdata(fam) - rankdata(clean)) / len(tr)
        threshold = float(np.quantile(disagreement, args.train_disag_quantile))
        train_keep = disagreement >= threshold
        print(f"[info] train disagreement q={args.train_disag_quantile}: keep {train_keep.sum():,}", flush=True)

    t0 = time.time()
    for k in args.folds:
        a, b = np.where(folds != k)[0], np.where(folds == k)[0]
        train_b = b[train_segment[b]]
        a = a[train_segment[a]]
        if train_keep is not None:
            a = a[train_keep[a]]
        real_y = y[a].copy()
        real_weight = np.ones(len(a), dtype=np.float64)
        conflicts = np.zeros(len(a), dtype=bool)
        if noise_rank is not None:
            confident = (noise_rank[a] >= 1.0 - args.noise_quantile) | (
                noise_rank[a] <= args.noise_quantile
            )
            conflicts = confident & (
                real_y != np.rint(noise_values[a]).astype(int)
            )
            if args.noise_mode == "flip":
                real_y[conflicts] = 1 - real_y[conflicts]
            else:
                real_weight[conflicts] = args.noise_down_weight
        Xa = np.vstack([X[a], Xt[tail_mask]])
        ya = np.concatenate([real_y, pseudo[tail_mask]])
        wa = np.concatenate([real_weight, np.full(tail_mask.sum(), args.pseudo_weight)])
        params = {
            "learning_rate": args.lr,
            "max_depth": args.depth,
            "min_child_weight": args.min_child_weight,
            "subsample": 0.8,
            "colsample_bytree": args.colsample,
            "reg_lambda": 5.0,
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "device": "cuda",
            "max_bin": 256,
            "seed": 42 + k + args.seed_offset,
            "nthread": 8,
        }
        if args.soft_pseudo:
            train_matrix = xgb.DMatrix(Xa, label=ya, weight=wa)
            model = xgb.train(params, train_matrix, num_boost_round=args.trees)
            pv = model.predict(xgb.DMatrix(X[train_b]))
            pt = model.predict(xgb.DMatrix(Xt))
        else:
            model = xgb.XGBClassifier(n_estimators=args.trees, **params)
            model.fit(Xa, ya, sample_weight=wa, verbose=False)
            pv = model.predict_proba(X[train_b])[:, 1]
            pt = model.predict_proba(Xt)[:, 1]
        auc = roc_auc_score(y[train_b], pv)
        print(f"[fold {k}] AUC {auc:.6f} elapsed={(time.time()-t0)/60:.1f} min", flush=True)
        pd.DataFrame({C.ID: tr[C.ID].to_numpy()[train_b], C.TARGET: pv}).to_csv(
            C.OOF / f"{args.name}_f{k}_oof.csv", index=False
        )
        np.save(C.ROOT / "preds" / f"{args.name}_f{k}_test.npy", pt)
        (C.LOGS / f"{args.name}_f{k}.json").write_text(json.dumps({
            "fold": k, "auc": float(auc), "tail": args.tail,
            "pseudo_weight": args.pseudo_weight, "trees": args.trees,
            "pseudo_low": args.pseudo_low,
            "pseudo_high": args.pseudo_high,
            "depth": args.depth, "lr": args.lr,
            "segment": args.segment,
            "stress_features": args.stress_features,
            "soft_pseudo": args.soft_pseudo,
            "fold_file": args.fold_file,
            "train_disag_quantile": args.train_disag_quantile,
            "teacher_file": str(teacher_path),
            "noise_quantile": args.noise_quantile,
            "noise_teacher": args.noise_teacher,
            "noise_mode": args.noise_mode,
            "noise_down_weight": args.noise_down_weight,
            "noise_conflicts": int(conflicts.sum()),
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
