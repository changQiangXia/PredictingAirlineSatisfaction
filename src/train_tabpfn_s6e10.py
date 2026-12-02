#!/usr/bin/env python3
"""TabPFN-3.5 members for S6E10, adapted from goodpjw2008's published script.

TabPFN carries the single largest weight in our stack (net +1.32, ~17% of the
weight mass), yet the public pool only has two of them (seeds 0 and 1, raw
features). This trains our own variants — extra seeds, original rows in the
context, and auxiliary features — which the public ecosystem does not contain.

Full-context fits in unified memory per the source script, so no subsampling
by default; --ctx subsamples for quick probes.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import s6e10_common as C

CKPT = C.ROOT / "cache" / "tabpfn_ckpt" / "tabpfn-v3.5-20260909.safetensors"
CKPT_FAST = C.ROOT / "cache" / "tabpfn_ckpt" / "tabpfn-v3.5-fast-20260909.safetensors"


def _combine_key(frame, spec):
    k = frame[spec[0]].astype(str)
    for c in spec[1:]:
        k = k + "|" + frame[c].astype(str)
    return k


def _te_maps(frame, yy, specs, smoothing=20.0):
    prior = float(np.mean(yy))
    maps = []
    for spec in specs:
        k = _combine_key(frame, spec)
        g = pd.DataFrame({"k": k.to_numpy(), "y": yy}).groupby("k", observed=True)["y"].agg(["sum", "count"])
        maps.append(((g["sum"] + prior * smoothing) / (g["count"] + smoothing), prior))
    return maps


def _te_apply(frame, maps, specs):
    out = np.zeros((len(frame), len(specs)), dtype=np.float32)
    for i, spec in enumerate(specs):
        enc, prior = maps[i]
        out[:, i] = _combine_key(frame, spec).map(enc).fillna(prior).to_numpy(np.float32)
    return out
ORIG_DIR = C.ROOT / "external" / "original"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--n-est", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=0, help="0 = full context")
    ap.add_argument("--ogctx", type=int, default=0, help="1 = append the original rows to the context")
    ap.add_argument("--feats", default="raw", choices=["raw", "aux"])
    ap.add_argument("--parts", default="",
                    help="extra feature parts, comma/plus separated: "
                         "catfd (Flight Distance as categorical), catfd10 (+FD//10), "
                         "catfdqK (+FD//K), catrat (13 ratings as categorical), "
                         "catage (Age as categorical), ragg (rating aggregates), cnt4 (count features)")
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--model", default="main", choices=["main", "fast"],
                    help="TabPFN-3.5 checkpoint; 'fast' has different weights (another member, not a seed)")
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--fold-list", nargs="*", type=int, default=None,
                    help="explicit subset of folds to run (chunked runs, merged later)")
    ap.add_argument("--cat-indices", type=int, default=1, help="1 = pass categorical column indices")
    ap.add_argument("--save-mem", type=int, default=0)
    ap.add_argument("--cpu-cache", type=int, default=0, help="1 = keep the KV cache on CPU RAM")
    ap.add_argument("--fit-mode", default="fit_with_cache",
                    choices=["fit_with_cache", "fit_preprocessors", "low_memory", "batched"],
                    help="TabPFN fit_mode; 'batched' builds caches per batch (small VRAM, slower)")
    args = ap.parse_args()

    from tabpfn import TabPFNClassifier

    train_raw, test_raw = C.load_raw()
    y = train_raw[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds_all = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    feats = [c for c in test_raw.columns if c != C.ID]
    cats = [c for c in C.RAW_CATS if c in feats]

    full = pd.concat([train_raw[feats], test_raw[feats]], ignore_index=True)
    for c in cats:
        full[c] = full[c].astype("category").cat.codes
    full["arrival_delay_in_minutes"] = full["arrival_delay_in_minutes"].fillna(-1)

    if args.feats == "aux":
        tr_o = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
        te_o = pd.read_parquet(C.ROOT / "nn_features_test.parquet")
        aux = [c for c in tr_o.columns if c.startswith("om_") or c.startswith("orig_")]
        a = pd.concat([tr_o[[C.ID] + aux], te_o[[C.ID] + aux]], ignore_index=True)
        for c in aux:
            a[c] = a[c].fillna(a[c].median()).astype(np.float32)
        full = pd.concat([full, a[aux]], axis=1)
        print(f"[info] aux features: {len(aux)}")

    # --- extra feature parts ported from the public TabPFN recipe (shared6/train_tabpfn.py) ---
    import re as _re
    parts = [p for p in _re.split(r"[,+]", args.parts) if p]
    extra_cats = []
    if "ragg" in parts:
        r = full[C.RATINGS]
        full["r_mean"], full["r_std"] = r.mean(1), r.std(1)
        full["r_min"], full["r_max"] = r.min(1), r.max(1)
        full["r_zero"] = (r == 0).sum(1)
        full["r_inflight"] = full[["inflight_wifi_service", "food_and_drink", "seat_comfort",
                                   "inflight_entertainment", "on_board_service"]].mean(1)
        full["r_preflight"] = full[["departure_arrival_time_convenient", "ease_of_online_booking",
                                    "gate_location", "online_boarding", "checkin_service"]].mean(1)
    if "auxev" in parts:
        tr_e = pd.read_csv(C.ROOT / "external" / "aux_ev_features_train.csv")
        te_e = pd.read_csv(C.ROOT / "external" / "aux_ev_features_test.csv")
        ev = pd.concat([tr_e, te_e], ignore_index=True).drop(columns=[C.ID])
        for c in ev.columns:
            full[c] = ev[c].to_numpy(np.float32)
        print(f"[info] aux_ev columns added: {len(ev.columns)}")
    if "cnt4" in parts:
        for c in ["age", "departure_delay_in_minutes", "arrival_delay_in_minutes"]:
            full["cnt_" + c] = full[c].map(full[c].value_counts()).fillna(0).astype(np.float32)
    if "catfd" in parts or any(p.startswith("catfdq") for p in parts) or "catfd10" in parts:
        extra_cats.append("flight_distance")
    if "catfd10" in parts:
        full["fd10"] = (full["flight_distance"] // 10).astype(np.float32)
        extra_cats.append("fd10")
    for p in parts:
        if p.startswith("catfdq"):
            k = int(p[6:])
            full[f"fdq{k}"] = (full["flight_distance"] // k).astype(np.float32)
            extra_cats.append(f"fdq{k}")
    if "catrat" in parts:
        extra_cats += list(C.RATINGS)
    if "catage" in parts:
        extra_cats.append("age")
    if parts:
        print(f"[info] parts={parts} extra categorical cols={extra_cats}")

    # fold-safe target encodings as TabPFN *input features* (public recipe "te"/"te6")
    te_specs = []
    if "te" in parts:
        te_specs += [["flight_distance"], ["flight_distance", "class"]]
    if "te6" in parts:
        te_specs += [["flight_distance"], ["age"], ["flight_distance", "class"],
                     ["flight_distance", "type_of_travel"],
                     ["flight_distance", "class", "type_of_travel"],
                     ["flight_distance", "age"]]
    te_specs = [s for i, s in enumerate(te_specs) if s not in te_specs[:i]]
    if te_specs:
        print(f"[info] target-encoding specs: {te_specs}")

    cat_idx = [full.columns.get_loc(c) for c in cats] + [full.columns.get_loc(c) for c in extra_cats]
    X = full.to_numpy(dtype=np.float32)
    Xtr, Xte = X[: len(train_raw)], X[len(train_raw):]
    print(f"[info] X tr={Xtr.shape} te={Xte.shape} cat_idx={cat_idx}")

    Xog = yog = None
    if args.ogctx:
        if parts or te_specs:
            raise SystemExit("--ogctx combined with --parts/te is not supported yet")
        og = pd.read_csv(ORIG_DIR / "train.csv")
        og2 = pd.read_csv(ORIG_DIR / "test.csv")
        og = pd.concat([og, og2], ignore_index=True)
        og = og.drop(columns=[c for c in og.columns if str(c).startswith("Unnamed")], errors="ignore")
        og.columns = [C.slug(c) for c in og.columns]
        yog = og[C.TARGET].map({"satisfied": 1, "neutral or dissatisfied": 0}).astype(int).to_numpy()
        O = og[feats].copy()
        for c in cats:
            vocab = sorted(set(train_raw[c].astype(str)) | set(test_raw[c].astype(str)))
            O[c] = pd.Categorical(O[c].astype(str), categories=vocab).codes
        O["arrival_delay_in_minutes"] = O["arrival_delay_in_minutes"].fillna(-1)
        Xog = O.to_numpy(dtype=np.float32)
        print(f"[info] original context: {Xog.shape}")

    oof = np.zeros(len(Xtr))
    test_pred = np.zeros(len(Xte))
    fl = sorted(np.unique(folds_all))
    if args.max_folds:
        fl = fl[: args.max_folds]
    if args.fold_list:
        keep = set(args.fold_list)
        fl = [k for k in fl if k in keep]
        print(f"[info] fold subset -> {fl}")
    fl = [int(k) for k in fl]
    t0 = time.time()
    for k in fl:
        a = np.where(folds_all != k)[0]
        b = np.where(folds_all == k)[0]
        if args.ctx:
            a = np.random.RandomState(0).choice(a, args.ctx, replace=False)
        te_tr = te_b = te_te = None
        if te_specs:
            from sklearn.model_selection import StratifiedKFold
            full_maps = _te_maps(full.iloc[a], y[a], te_specs)
            te_b = _te_apply(full.iloc[b], full_maps, te_specs)
            te_te = _te_apply(full.iloc[len(train_raw):], full_maps, te_specs)
            te_tr = np.zeros((len(a), len(te_specs)), dtype=np.float32)
            inner = StratifiedKFold(5, shuffle=True, random_state=42)
            for i_tr, i_va in inner.split(np.zeros(len(a)), y[a]):
                m = _te_maps(full.iloc[a[i_tr]], y[a[i_tr]], te_specs)
                te_tr[i_va] = _te_apply(full.iloc[a[i_va]], m, te_specs)
            print(f"   [te] {len(te_specs)} fold-safe TE columns added", flush=True)
        va = np.zeros(len(b))
        for s in args.seeds:
            ckpt = CKPT if args.model == "main" else CKPT_FAST
            if not ckpt.exists():
                raise SystemExit(f"checkpoint missing: {ckpt}")
            kw = dict(model_path=str(ckpt), n_estimators=args.n_est, random_state=s,
                      device="cuda", ignore_pretraining_limits=True,
                      fit_mode=args.fit_mode, kv_cache_precision=args.kv,
                      inference_precision="autocast")
            if args.cat_indices:
                kw["categorical_features_indices"] = cat_idx
            if args.save_mem:
                kw["memory_saving_mode"] = True
            if args.cpu_cache:
                kw["keep_cache_on_device"] = False
            clf = TabPFNClassifier(**kw)
            if te_specs:
                Xa_ = np.column_stack([Xtr[a], te_tr])
                Xb_ = np.column_stack([Xtr[b], te_b])
                Xt_ = np.column_stack([Xte, te_te])
            else:
                Xa_, Xb_, Xt_ = Xtr[a], Xtr[b], Xte
            Xa, ya = Xa_, y[a]
            if args.ogctx:
                Xa = np.vstack([Xa, Xog]); ya = np.concatenate([ya, yog])
            clf.fit(Xa, ya)
            # chunked prediction: with a 560k-row context, inference (not fitting) is the
            # memory peak (public script note: first batch blew past 100 GB on a shared-mem box)
            def _predict(Z, chunk=32768):
                out = np.empty(len(Z), dtype=np.float64)
                for i in range(0, len(Z), chunk):
                    out[i:i + chunk] = clf.predict_proba(Z[i:i + chunk])[:, 1]
                return out

            va += _predict(Xb_) / len(args.seeds)
            test_pred += _predict(Xt_) / (len(fl) * len(args.seeds))
        oof[b] = va
        print(f"   fold {k}: {roc_auc_score(y[b], va):.6f}  ({time.time()-t0:.0f}s)", flush=True)
        try:  # crash checkpoint: a restart costs at most the current fold
            pd.DataFrame({C.ID: train_raw[C.ID], C.TARGET: oof, C.FOLD: folds_all}).to_csv(
                C.OOF / f"{args.name}_oof.csv", index=False)
            pd.DataFrame({C.ID: test_raw[C.ID], C.TARGET: test_pred}).to_csv(
                C.SUBMISSIONS / f"{args.name}.csv", index=False)
            done = [int(f) for f in fl if oof[folds_all == f].any()]
            (C.LOGS / f"{args.name}_partial.json").write_text(json.dumps(
                dict(name=args.name, fold_list=fl, done_folds=done,
                     elapsed_s=round(time.time() - t0, 1)), indent=2))
        except Exception as exc:
            print(f"   [warn] checkpoint failed: {type(exc).__name__}: {exc}", flush=True)

    mask = np.isin(folds_all, fl)
    auc = roc_auc_score(y[mask], oof[mask])
    print(f"[result] {args.name} OOF AUC = {auc:.6f}")
    pd.DataFrame({C.ID: train_raw[C.ID], C.TARGET: oof, C.FOLD: folds_all}).to_csv(
        C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({C.ID: test_raw[C.ID], C.TARGET: test_pred}).to_csv(
        C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(
        dict(name=args.name, oof_auc=auc, seeds=args.seeds, ogctx=args.ogctx,
             feats=args.feats, ctx=args.ctx, n_est=args.n_est, parts=args.parts,
             model=args.model, fold_list=fl), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
