#!/usr/bin/env python3
"""Build features from the ORIGINAL (real) airline satisfaction dataset.

The synthetic competition data was generated from this real survey dataset, so
the real rows carry the parent conditional structure without the synthetic
noise. Two kinds of features come out of it:

  1. orig_proba / orig_logit - a model trained on real rows and applied to the
     synthetic rows.
  2. orig_te_* - target/count encodings computed from real labels.

Neither the real labels nor the real rows are part of our CV folds, so these
columns carry no fold leakage. Rules check: the competition's general rules
allow external data unless the host prohibits it, and no specific clause
prohibits this dataset.

Outputs:
  external/orig_features_train.csv  (id + orig_* columns)
  external/orig_features_test.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import s6e10_common as C

ORIG_DIR = C.ROOT / "external" / "original"
OUT_TRAIN = C.ROOT / "external" / "orig_features_train.csv"
OUT_TEST = C.ROOT / "external" / "orig_features_test.csv"
OUT_ROWS = C.ROOT / "external" / "orig_rows.csv"

ORIG_TARGET_MAP = {"satisfied": 1, "neutral or dissatisfied": 0}
TE_KEYS = ["flight_distance", "class_travel", "age", "dist_bin128"]


def load_original(feature_set: str):
    tr = pd.read_csv(ORIG_DIR / "train.csv")
    te = pd.read_csv(ORIG_DIR / "test.csv")
    orig = pd.concat([tr, te], ignore_index=True)
    orig = orig.drop(columns=[c for c in orig.columns if c.startswith("Unnamed")], errors="ignore")
    orig.columns = [C.slug(c) for c in orig.columns]
    # our synthetic data has no `inflight_service` column; drop it so the model
    # is trained on exactly the shared feature set
    orig = orig.drop(columns=["inflight_service"], errors="ignore")
    y = orig[C.TARGET].map(ORIG_TARGET_MAP).astype(np.int8).to_numpy()
    x = orig.drop(columns=[C.TARGET, "id"])
    x = C.FEATURE_SETS[feature_set](x)
    return x, y


def build_teacher(x_orig, y_orig, x_train, x_test, feature_set: str, seed: int = 42):
    """Train on real rows (OOF-averaged) and predict the synthetic rows."""
    cols = [c for c in x_train.columns if c in x_orig.columns]
    xo = x_orig[cols]
    xtr = x_train[cols]
    xte = x_test[cols]

    for c in C.ALL_CATS:
        if c in cols:
            cats = pd.Index(sorted(set(xo[c].astype(str)) | set(xtr[c].astype(str)) | set(xte[c].astype(str))))
            xo[c] = pd.Categorical(xo[c].astype(str), categories=cats)
            xtr[c] = pd.Categorical(xtr[c].astype(str), categories=cats)
            xte[c] = pd.Categorical(xte[c].astype(str), categories=cats)

    import lightgbm as lgb

    cat_cols = [c for c in cols if str(xtr[c].dtype) == "category"]

    def cv_oof(params, seed):
        """Honest out-of-fold teacher scores on the real rows."""
        oof = np.zeros(len(xo))
        best_rounds = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr_idx, va_idx in skf.split(np.zeros(len(xo)), y_orig):
            dtr = lgb.Dataset(xo.iloc[tr_idx], label=y_orig[tr_idx], categorical_feature=cat_cols)
            dva = lgb.Dataset(xo.iloc[va_idx], label=y_orig[va_idx], reference=dtr)
            b = lgb.train(params, dtr, num_boost_round=6000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(200, verbose=False)])
            best_rounds.append(b.best_iteration)
            oof[va_idx] = b.predict(xo.iloc[va_idx], num_iteration=b.best_iteration)
        return oof, best_rounds

    def run_teacher(params, seeds):
        """CV to size the model, then average full fits over several seeds."""
        oof, best_rounds = cv_oof(params, seed)
        cv_auc = roc_auc_score(y_orig, oof)
        # 1.25x the CV-optimal mean, the same over-training margin used by the
        # Playground S6E2 winner for the final full-data refit
        n_rounds = int(np.mean(best_rounds) * 1.25)
        dall = lgb.Dataset(xo, label=y_orig, categorical_feature=cat_cols)
        tr_preds, te_preds = [], []
        for s in seeds:
            p = dict(params, seed=s, bagging_seed=s + 1, feature_fraction_seed=s + 2)
            m = lgb.train(p, dall, num_boost_round=n_rounds)
            tr_preds.append(m.predict(xtr))
            te_preds.append(m.predict(xte))
        return cv_auc, n_rounds, np.mean(tr_preds, axis=0), np.mean(te_preds, axis=0), oof

    base = dict(
        objective="binary", metric="auc", verbose=-1, num_threads=10,
        bagging_freq=1, min_child_samples=40,
    )
    views = {
        "orig": dict(base, learning_rate=0.03, num_leaves=64, feature_fraction=0.8,
                     bagging_fraction=0.85, lambda_l2=1.0),
        "origb": dict(base, learning_rate=0.02, num_leaves=160, feature_fraction=0.6,
                      bagging_fraction=0.7, lambda_l1=1.0, lambda_l2=5.0),
    }
    feats_train, feats_test, oof_preds = {}, {}, {}
    for name, params in views.items():
        cv_auc, n_rounds, ptr, pte, oof = run_teacher(
            params, seeds=[seed, seed + 101, seed + 202]
        )
        print(f"[teacher:{name}] real-data CV AUC = {cv_auc:.6f} | rounds = {n_rounds}")
        feats_train[name] = ptr
        feats_test[name] = pte
        oof_preds[name] = oof
    return feats_train, feats_test, oof_preds


def build_te(x_orig, y_orig, x_train, x_test):
    """Target/count encodings computed from real labels (no fold leakage)."""
    prior = float(np.mean(y_orig))
    smooth = 20.0
    tr_out, te_out = pd.DataFrame(index=x_train.index), pd.DataFrame(index=x_test.index)
    for key in TE_KEYS:
        if key not in x_orig.columns:
            continue
        src = x_orig[key].astype(str)
        agg = pd.DataFrame({"k": src.to_numpy(), "y": y_orig}).groupby("k")["y"].agg(["sum", "count"])
        te_map = (agg["sum"] + prior * smooth) / (agg["count"] + smooth)
        cnt_map = agg["count"]
        tr_out[f"orig_te_{key}"] = x_train[key].astype(str).map(te_map).astype(np.float32).fillna(prior)
        te_out[f"orig_te_{key}"] = x_test[key].astype(str).map(te_map).astype(np.float32).fillna(prior)
        tr_out[f"orig_cnt_{key}"] = x_train[key].astype(str).map(cnt_map).astype(np.float32).fillna(0)
        te_out[f"orig_cnt_{key}"] = x_test[key].astype(str).map(cnt_map).astype(np.float32).fillna(0)
    return tr_out, te_out


def main() -> int:
    feature_set = "v2"
    train_raw, test_raw = C.load_raw()
    train_f = C.FEATURE_SETS[feature_set](train_raw.drop(columns=[C.TARGET, C.ID]))
    test_f = C.FEATURE_SETS[feature_set](test_raw.drop(columns=[C.ID]))
    x_orig, y_orig = load_original(feature_set)

    print(f"[info] original rows={len(x_orig)} cols={x_orig.shape[1]} "
          f"| synthetic train={len(train_f)} test={len(test_f)}")

    feats_train, feats_test, oof_preds = build_teacher(
        x_orig, y_orig, train_f, test_f, feature_set
    )
    eps = 1e-6
    tr = pd.DataFrame({C.ID: train_raw[C.ID].to_numpy()})
    te = pd.DataFrame({C.ID: test_raw[C.ID].to_numpy()})
    for view, ptr in feats_train.items():
        pte = feats_test[view]
        stem = "orig" if view == "orig" else view
        for frame, p in ((tr, ptr), (te, pte)):
            pc = np.clip(p, eps, 1 - eps)
            frame[f"{stem}_proba"] = p
            frame[f"{stem}_logit"] = np.log(pc / (1 - pc))

    tr_te, te_te = build_te(x_orig, y_orig, train_f, test_f)
    tr = pd.concat([tr.reset_index(drop=True), tr_te.reset_index(drop=True)], axis=1)
    te = pd.concat([te.reset_index(drop=True), te_te.reset_index(drop=True)], axis=1)

    tr.to_csv(OUT_TRAIN, index=False)
    te.to_csv(OUT_TEST, index=False)
    print(f"[info] wrote {OUT_TRAIN} {tr.shape} and {OUT_TEST} {te.shape}")

    # Real rows, engineered with the same feature code path, carrying their
    # honest out-of-fold teacher scores, so they can be appended to training.
    raw_rows = pd.read_csv(ORIG_DIR / "train.csv")
    raw_rows = raw_rows.drop(
        columns=[c for c in raw_rows.columns if str(c).startswith("Unnamed")], errors="ignore"
    )
    raw_rows.columns = [C.slug(c) for c in raw_rows.columns]
    n_rows = len(raw_rows)
    y_rows = raw_rows.pop(C.TARGET).map(ORIG_TARGET_MAP).astype(np.int8).to_numpy()
    raw_rows = raw_rows.drop(columns=["inflight_service", "id"], errors="ignore")
    x_rows = C.FEATURE_SETS["v1"](raw_rows)
    rows = x_rows.reset_index(drop=True)
    for view, oof in oof_preds.items():
        stem = "orig" if view == "orig" else view
        oof = oof[:n_rows]
        pc = np.clip(oof, eps, 1 - eps)
        rows[f"{stem}_proba"] = oof
        rows[f"{stem}_logit"] = np.log(pc / (1 - pc))
    rows[C.TARGET] = y_rows
    rows.to_csv(OUT_ROWS, index=False)
    print(f"[info] wrote {OUT_ROWS} {rows.shape}")
    print("[info] columns:", list(tr.columns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
