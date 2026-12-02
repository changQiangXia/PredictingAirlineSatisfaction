#!/usr/bin/env python3
"""Fine-tuned TabPFN-3.5 members for S6E10 (Chris Deotte's recipe, discussion 749010).

Zero-shot TabPFN-3.5 already sits in our pool; fine-tuning it end-to-end on
train.csv adds a member the public area does not have (nobody has published
fine-tuned TFM predictions).  Recipe knobs copied from the discussion:

  * lr 1e-5 (AdamW, wd 0.01), cosine schedule with warm-up, grad clip 1
  * each step = one chunk of rows (80% context / 20% query, loss on the query)
  * the chunk size is the main lever: 24k-100k rows, activation checkpointing
  * after fine-tuning: infer with n_estimators=8, full context, mixed precision

Per-fold outputs make the run restart-safe: ``oof/<name>_f<k>_oof.csv`` holds the
validation-fold predictions and ``preds/<name>_f<k>_test.npy`` the test
predictions of that fold's model.

    python src/finetune_tabpfn_s6e10.py --name ftpfn_raw --fold-list 0 \
        --epochs 3 --samples 20000 --train-rows 120000 --val-rows 40000 --time-limit 900
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C

CKPT = C.ROOT / "cache" / "tabpfn_ckpt" / "tabpfn-v3.5-20260909.safetensors"
CKPT_FAST = C.ROOT / "cache" / "tabpfn_ckpt" / "tabpfn-v3.5-fast-20260909.safetensors"
PREDS = C.ROOT / "preds"


def build_data(fold_file: str, parts: str = ""):
    """Raw 21 columns (+ optional static feature parts), categoricals as integer codes."""
    import re

    train_raw, test_raw = C.load_raw()
    y = train_raw[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    feats = [c for c in test_raw.columns if c != C.ID]
    cats = [c for c in C.RAW_CATS if c in feats]

    full = pd.concat([train_raw[feats], test_raw[feats]], ignore_index=True)
    for c in cats:
        full[c] = full[c].astype("category").cat.codes
    full["arrival_delay_in_minutes"] = full["arrival_delay_in_minutes"].fillna(-1)

    plist = [p for p in re.split(r"[,+]", parts) if p]
    extra_cats = []
    if "ragg" in plist:
        r = full[C.RATINGS]
        full["r_mean"], full["r_std"] = r.mean(1), r.std(1)
        full["r_min"], full["r_max"] = r.min(1), r.max(1)
        full["r_zero"] = (r == 0).sum(1)
    if "cnt4" in plist:
        for c in ["age", "departure_delay_in_minutes", "arrival_delay_in_minutes"]:
            full["cnt_" + c] = full[c].map(full[c].value_counts()).fillna(0).astype(np.float32)
    if "catfd" in plist or "catfd10" in plist or any(p.startswith("catfdq") for p in plist):
        extra_cats.append("flight_distance")
    if "catfd10" in plist:
        full["fd10"] = (full["flight_distance"] // 10).astype(np.float32)
        extra_cats.append("fd10")
    for p in plist:
        if p.startswith("catfdq"):
            kk = int(p[6:])
            full[f"fdq{kk}"] = (full["flight_distance"] // kk).astype(np.float32)
            extra_cats.append(f"fdq{kk}")
    if "catrat" in plist:
        extra_cats += list(C.RATINGS)
    if "catage" in plist:
        extra_cats.append("age")

    cat_idx = [full.columns.get_loc(c) for c in cats + extra_cats]
    if plist:
        print(f"[info] parts={plist} extra categoricals={extra_cats}", flush=True)
    X = full.to_numpy(dtype=np.float32)
    n_tr = len(train_raw)
    keys = {c: full[c].to_numpy() for c in ["flight_distance", "class", "type_of_travel", "age"]}
    return (X[:n_tr], X[n_tr:], y, folds, cat_idx, train_raw[C.ID].to_numpy(), test_raw[C.ID].to_numpy(), keys)


def _te_matrix(keys, specs, a, y_a, rows, smoothing=20.0):
    """Target encode on the fold's training rows only, then apply to `rows`."""
    prior = float(np.mean(y_a))
    cols = []
    for spec in specs:
        k_key = keys[spec[0]][a].astype(str)
        for c in spec[1:]:
            k_key = np.char.add(k_key, np.char.add("|", keys[c][a].astype(str)))
        g = pd.DataFrame({"k": k_key, "y": y_a}).groupby("k", observed=True)["y"].agg(["sum", "count"])
        mapping = (g["sum"] + prior * smoothing) / (g["count"] + smoothing)
        k_row = keys[spec[0]][rows].astype(str)
        for c in spec[1:]:
            k_row = np.char.add(k_row, np.char.add("|", keys[c][rows].astype(str)))
        cols.append(pd.Series(k_row).map(mapping).fillna(prior).to_numpy(np.float32))
    return np.stack(cols, axis=1) if cols else None


def te_specs_from(parts: str):
    """Fold-safe target-encoding specs (computed on each fold's training part only)."""
    import re

    plist = [p for p in re.split(r"[,+]", parts) if p]
    specs = []
    if "te" in plist:
        specs += [["flight_distance"], ["flight_distance", "class"]]
    if "te6" in plist:
        specs += [["flight_distance"], ["age"], ["flight_distance", "class"],
                  ["flight_distance", "type_of_travel"], ["flight_distance", "class", "type_of_travel"],
                  ["flight_distance", "age"]]
    out = []
    for s in specs:
        if s not in out:
            out.append(s)
    return out


def predict_chunked(model, X, chunk: int = 50_000):
    """Predict in row blocks: a single 300k-row call OOMs a 24GB card at full context."""
    out = []
    for i in range(0, len(X), chunk):
        out.append(model.predict_proba(X[i:i + chunk])[:, 1])
    return np.concatenate(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--fold-list", nargs="*", type=int, default=None)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--samples", type=int, default=100_000,
                    help="n_finetune_ctx_plus_query_samples per step (chunk size)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--time-limit", type=int, default=0, help="seconds for the fine-tuning loop; 0 = none")
    ap.add_argument("--train-rows", type=int, default=0, help="subsample the fold's training rows (0 = all)")
    ap.add_argument("--val-rows", type=int, default=0, help="subsample rows to predict (0 = all)")
    ap.add_argument("--n-est-infer", type=int, default=8)
    ap.add_argument("--n-est-finetune", type=int, default=1,
                    help="estimators active during the fine-tuning step (memory driver: 2 OOMs a 24GB card at chunk>=40k)")
    ap.add_argument("--n-est-val", type=int, default=1)
    ap.add_argument("--predict-chunk", type=int, default=50_000,
                    help="rows per predict_proba call (peak-memory control)")
    ap.add_argument("--model", default="main", choices=["main", "fast"])
    ap.add_argument("--val-split", type=float, default=0.05,
                    help="fraction of the training rows held out inside fit for early stopping")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parts", default="",
                    help="extra feature parts (comma/plus separated): catfd, catfd10, catfdqK, catrat, catage, ragg, cnt4, te, te6")
    ap.add_argument("--predict-test", type=int, default=1)
    ap.add_argument("--force", type=int, default=0, help="1 = rerun folds whose outputs already exist")
    args = ap.parse_args()

    import torch
    from tabpfn.constants import ModelVersion
    from tabpfn.finetuning import FinetunedTabPFNClassifier

    Xtr, Xte, y, folds, cat_idx, train_ids, test_ids, keys = build_data(args.fold_file, args.parts)
    specs = te_specs_from(args.parts)
    if specs:
        print(f"[info] fold-safe target encodings: {specs}", flush=True)
    print(f"[info] X tr={Xtr.shape} te={Xte.shape} cat_idx={cat_idx} folds={np.bincount(folds).tolist()}", flush=True)
    te_rows = np.arange(len(Xtr), len(Xtr) + len(Xte))

    fl = sorted(int(k) for k in np.unique(folds))
    if args.fold_list:
        keep = set(args.fold_list)
        fl = [k for k in fl if k in keep]
    ckpt = CKPT if args.model == "main" else CKPT_FAST
    # Deotte's version: fine-tune on v3.5 even when the fast checkpoint exists (different weights = another member)
    version = ModelVersion.V3_5

    rng = np.random.default_rng(args.seed)
    for k in fl:
        oof_path = C.OOF / f"{args.name}_f{k}_oof.csv"
        test_path = PREDS / f"{args.name}_f{k}_test.npy"
        if not args.force and oof_path.exists() and (not args.predict_test or test_path.exists()):
            print(f"[skip] fold {k}: outputs exist ({oof_path.name})", flush=True)
            continue

        a = np.where(folds != k)[0]
        b = np.where(folds == k)[0]
        if args.train_rows and len(a) > args.train_rows:
            a = rng.choice(a, args.train_rows, replace=False)
        b_eval = b
        if args.val_rows and len(b_eval) > args.val_rows:
            b_eval = rng.choice(b_eval, args.val_rows, replace=False)

        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        model = FinetunedTabPFNClassifier(
            device="cuda",
            epochs=args.epochs,
            time_limit=(args.time_limit or None),
            learning_rate=args.lr,
            weight_decay=0.01,
            validation_split_ratio=args.val_split,
            n_finetune_ctx_plus_query_samples=args.samples,
            finetune_ctx_query_split_ratio=0.2,
            n_estimators_finetune=args.n_est_finetune,
            n_estimators_validation=args.n_est_val,
            n_estimators_final_inference=args.n_est_infer,
            use_activation_checkpointing=True,
            random_state=args.seed + k,
            eval_metric="roc_auc",
            model_version=version,
            extra_classifier_kwargs={
                "model_path": str(ckpt) if ckpt.exists() else None,
                "categorical_features_indices": cat_idx,
                "ignore_pretraining_limits": True,
                "memory_saving_mode": True,
                "show_progress_bar": False,
            },
        )
        # output_dir enables per-epoch checkpointing, so an interrupted run resumes instead of restarting
        ckpt_dir = C.ROOT / "checkpoints" / f"ftpfn_{args.name}_f{k}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        Xa, Xb, Xt = Xtr[a], Xtr[b_eval], Xte
        if specs:
            # training rows get inner-fold encodings (same convention as train_tabpfn_s6e10.py),
            # otherwise a row's own label leaks into its TE and train/val distributions diverge
            from sklearn.model_selection import StratifiedKFold

            te_a = np.zeros((len(a), len(specs)), dtype=np.float32)
            inner = StratifiedKFold(5, shuffle=True, random_state=42)
            for i_tr, i_va in inner.split(np.zeros(len(a)), y[a]):
                te_a[i_va] = _te_matrix(keys, specs, a[i_tr], y[a][i_tr], a[i_va])
            Xa = np.hstack([Xa, te_a])
            Xb = np.hstack([Xb, _te_matrix(keys, specs, a, y[a], b_eval)])
            Xt = np.hstack([Xt, _te_matrix(keys, specs, a, y[a], te_rows)])
        model.fit(Xa, y[a], output_dir=ckpt_dir)
        t_fit = time.time() - t0

        t1 = time.time()
        p_val = predict_chunked(model, Xb, args.predict_chunk)
        t_val = time.time() - t1
        peak = torch.cuda.max_memory_allocated() / 2**30
        auc = float(roc_auc_score(y[b_eval], p_val))
        print(f"[fold {k}] fine-tune {t_fit/60:.1f} min | predict {len(b_eval):,} rows in {t_val/60:.1f} min "
              f"| val AUC {auc:.6f} | peak VRAM {peak:.1f} GB", flush=True)

        pd.DataFrame({"id": train_ids[b_eval], C.TARGET: p_val}).to_csv(oof_path, index=False)
        if args.predict_test:
            p_te = predict_chunked(model, Xt, args.predict_chunk)
            np.save(test_path, p_te)
            print(f"[fold {k}] wrote {oof_path.name} + {test_path.name} (total {(time.time()-t0)/60:.1f} min)", flush=True)
        json.dump({"fold": k, "auc": auc, "minutes_fit": t_fit / 60, "peak_gb": peak,
                   "samples": args.samples, "epochs": args.epochs, "lr": args.lr,
                   "train_rows": int(len(a)), "val_rows": int(len(b_eval))},
                  open(C.LOGS / f"ftpfn_{args.name}_f{k}.json", "w"), indent=1)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
