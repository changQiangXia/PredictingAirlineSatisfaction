#!/usr/bin/env python3
"""RealMLP on Demidov's feature engineering *plus* our own feature families.

His published RealMLP scores OOF 0.961176; our earlier RealMLP on our own
features only reached 0.960666 — a 0.0005 gap that is the one quantified,
evidence-backed weakness left in our pool.

His recipe (from yekenot/ps-s6-e10-realmlp-pytabkit), reproduced here verbatim:
  * a categorical twin (factorised codes) of every numeric column
  * count encoding for the 4 object columns + Leg room service
  * three interaction combos: (Class,Type of Travel,Gender),
    (Class,Type of Travel,Age), (Flight Distance,Departure/Arrival time convenient)
  * per-fold target encoding of those combos (sklearn TargetEncoder, cv=5)

On top we append our own families: original-data teacher logits, original-data
target means per value (om_*), route-profile counts and fold-safe TE features
from nn_features_*.parquet. Model = RealMLP_TD with his hyper-parameters.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder

import s6e10_common as C

PARAMS = {
    "verbosity": 0, "val_metric_name": "1-auc_ovr", "n_ens": 8, "n_epochs": 3,
    "batch_size": 256, "use_early_stopping": False,
    "early_stopping_additive_patience": 10, "early_stopping_multiplicative_patience": 1,
    "lr": 0.053, "wd": 0.015, "sq_mom": 0.988, "lr_sched": "flat_anneal",
    "wd_sched": "cos_log_15", "first_layer_lr_factor": 0.25, "embedding_size": 5,
    "max_one_hot_cat_size": 18, "hidden_sizes": [512, 256, 128], "act": "silu",
    "p_drop": 0.05, "p_drop_sched": "invsqrtp1e-3",
    "plr_hidden_1": 16, "plr_hidden_2": 8, "plr_act_name": "gelu",
    "plr_lr_factor": 0.1151, "plr_sigma": 2.33, "ls_eps": 0.01, "ls_eps_sched": "sqrt_cos",
    "add_front_scale": False, "bias_init_mode": "neg-uniform-dynamic-2",
    "tfms": ["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"],
}

IMPORTANT_COMBOS = [
    ("Class", "Type of Travel", "Gender"),
    ("Class", "Type of Travel", "Age"),
    ("Flight Distance", "Departure/Arrival time convenient"),
]


def demidov_fe(base: pd.DataFrame, other: pd.DataFrame):
    """His feature_engineering(), applied consistently to train and test."""
    cat_cols = base.select_dtypes(include=["object"]).columns.tolist()
    num_cols = base.select_dtypes(exclude=["object"]).columns.tolist()
    maps: dict = {}

    def run(df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()
        for c in cat_cols:
            df[c] = df[c].fillna("missing")
        for c in num_cols:
            df[c] = df[c].fillna(0.0)
        for c in num_cols:
            name = f"{c}_cat_"
            if fit:
                codes, uniques = pd.factorize(df[c])
                maps[c] = uniques
            else:
                cmap = {v: i for i, v in enumerate(maps[c])}
                codes = df[c].map(cmap).fillna(-1).astype("int32")
            df[name] = pd.Categorical(codes)
        for c in cat_cols + ["Leg room service"]:
            name = f"_{c}_count"
            if fit:
                maps[name] = df[c].value_counts()
            df[name] = df[c].map(maps[name]).fillna(0).astype("int32")
        combo_names = []
        for cols in IMPORTANT_COMBOS:
            name = "_".join(cols) + "_"
            combo_names.append(name)
            s = df[cols[0]].astype(str)
            for c in cols[1:]:
                s = s + "_" + df[c].astype(str)
            if fit:
                codes, uniques = pd.factorize(s, sort=False)
                maps[name] = uniques
            else:
                cmap = {v: i for i, v in enumerate(maps[name])}
                codes = s.map(cmap).fillna(-1).astype("int32")
            df[name] = pd.Categorical(codes)
        return df, combo_names

    base2, combos = run(base, True)
    other2, _ = run(other, False)
    return base2, other2, combos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--fold-list", nargs="*", type=int, default=None,
                    help="explicit subset of folds to run (chunked runs, merged later)")
    ap.add_argument("--with-ours", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--n-epochs", type=int, default=3)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--arch", default="realmlp",
                    choices=["realmlp", "tabm", "ftt", "mlp_plr", "tabr"])
    ap.add_argument("--pseudo", default=None,
                    help="submission csv whose confident test rows are added to every training context")
    ap.add_argument("--pseudo-frac", type=float, default=0.10)
    ap.add_argument("--pseudo-prefix", default=None,
                    help="fold-safe pseudo labels: external/<prefix><k>.csv for each fold k")
    ap.add_argument("--aux", type=int, default=0, help="1 = append the auxiliary-task features")
    ap.add_argument("--add-orig", type=int, default=0, help="1 = add the real rows into every training context")
    ap.add_argument("--inner-val", type=int, default=0,
                    help="1 = let pytabkit carve its own validation split inside the training fold "
                         "(needed for models whose early stopping would otherwise select on the scored fold)")
    ap.add_argument("--feat-table", default="nn_features",
                    choices=["nn_features", "nn_features2"],
                    help="which with-ours feature table to merge (nn_features2 adds the public aux_ev columns)")
    ap.add_argument("--auxev", type=int, default=0,
                    help="1 = merge only the public aux_ev rating-expected-value columns")
    ap.add_argument("--plr-sigma", type=float, default=None,
                    help="override RealMLP's periodic-embedding scale (PyTabKit default 2.33; "
                         "Chris Deotte reports 32 gives +5.5e-4 on this competition because "
                         "Flight Distance has ~3.5k distinct route-like values)")
    args = ap.parse_args()

    import torch
    from pytabkit import RealMLP_TD_Classifier

    def _opt(name):
        try:
            import pytabkit
            return getattr(pytabkit, name)
        except Exception:
            return None

    ARCH = {"realmlp": RealMLP_TD_Classifier, "tabm": _opt("TabM_D_Classifier"),
            "ftt": _opt("FTT_D_Classifier"), "mlp_plr": _opt("MLP_PLR_D_Classifier"),
            "tabr": _opt("TabR_S_D_Classifier")}
    Cls = ARCH[args.arch]
    if Cls is None:
        raise SystemExit(f"{args.arch} unavailable")

    # read with the ORIGINAL column names: Demidov's FE keys off "Leg room service" etc.
    train_raw = pd.read_csv(C.INPUT / "train.csv")
    test_raw = pd.read_csv(C.INPUT / "test.csv")
    y = train_raw[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()

    # his pipeline drops ID *before* the dtype scan; keeping it makes `id` a
    # numeric feature and, worse, a ~700k-level categorical twin
    ids_tr = train_raw[C.ID].copy()
    ids_te = test_raw[C.ID].copy()
    Xr = train_raw.drop(columns=[C.TARGET, C.ID]).copy()
    Xt = test_raw.drop(columns=[C.ID]).copy()
    Xog = None
    if args.add_orig:
        og = pd.read_csv(C.ROOT / "external" / "original" / "train.csv")
        og2 = pd.read_csv(C.ROOT / "external" / "original" / "test.csv")
        og = pd.concat([og, og2], ignore_index=True)
        og = og.drop(columns=[c for c in og.columns if str(c).startswith("Unnamed")], errors="ignore")
        og.columns = [C.slug(c) for c in og.columns]
        yog = og[C.TARGET].map({"satisfied": 1, "neutral or dissatisfied": 0}).astype(int).to_numpy()
        og = og.drop(columns=[C.TARGET, "id", "inflight_service"], errors="ignore")
        other = pd.concat([Xt, og], ignore_index=True)
        Xr, other, combos = demidov_fe(Xr, other)
        Xog = other.iloc[len(Xt):].reset_index(drop=True)
        Xt = other.iloc[: len(Xt)].reset_index(drop=True)
        print(f"[info] original rows will join every training context: {Xog.shape}")
    else:
        Xr, Xt, combos = demidov_fe(Xr, Xt)
    Xr.insert(0, C.ID, ids_tr.to_numpy())
    Xt.insert(0, C.ID, ids_te.to_numpy())
    print(f"[info] Demidov FE -> {Xr.shape[1]} columns, combos={combos}")

    te_names = []
    if args.with_ours:
        tr_o = pd.read_parquet(C.ROOT / f"{args.feat_table}_train.parquet")
        te_o = pd.read_parquet(C.ROOT / f"{args.feat_table}_test.parquet")
        extra = [c for c in tr_o.columns if c not in (C.ID, C.FOLD, C.TARGET)]
        if args.auxev:
            extra = [c for c in extra if c.startswith("auxev_")]
        Xr = Xr.merge(tr_o[[C.ID] + extra], on=C.ID, how="left")
        Xt = Xt.merge(te_o[[C.ID] + extra], on=C.ID, how="left")
        print(f"[info] + our families -> {Xr.shape[1]} columns")
        # pytabkit rejects NaN in continuous columns; make every extra column
        # NaN-free without changing its type semantics
        for c in extra:
            if str(Xr[c].dtype) in ("object", "category", "string"):
                Xr[c] = Xr[c].astype(str).fillna("missing")
                Xt[c] = Xt[c].astype(str).fillna("missing")
                vals = pd.Index(sorted(set(Xr[c]) | set(Xt[c])))
                Xr[c] = pd.Categorical(Xr[c], categories=vals)
                Xt[c] = pd.Categorical(Xt[c], categories=vals)
            else:
                med = Xr[c].median()
                Xr[c] = Xr[c].fillna(med).astype(np.float32)
                Xt[c] = Xt[c].fillna(med).astype(np.float32)

    feat_cols = [c for c in Xr.columns if c != C.ID]
    if args.aux:
        a_tr = pd.read_csv(C.ROOT / "external" / "aux_features_train.csv")
        a_te = pd.read_csv(C.ROOT / "external" / "aux_features_test.csv")
        acols = [c for c in a_tr.columns if c != C.ID]
        Xr = Xr.merge(a_tr, on=C.ID, how="left")
        Xt = Xt.merge(a_te, on=C.ID, how="left")
        for c in acols:
            med = Xr[c].median()
            Xr[c] = Xr[c].fillna(med).astype(np.float32)
            Xt[c] = Xt[c].fillna(med).astype(np.float32)
        feat_cols = [c for c in Xr.columns if c != C.ID]
        print(f"[info] + {len(acols)} auxiliary-task features -> {len(feat_cols)} cols")
    for c in feat_cols:
        if Xt[c].dtype != Xr[c].dtype:
            Xt[c] = Xt[c].astype(Xr[c].dtype)

    oof = np.zeros(len(Xr))
    test_pred = np.zeros(len(Xt))
    fl = sorted(np.unique(folds))
    if args.max_folds:
        fl = fl[: args.max_folds]
    if args.fold_list:
        keep = set(args.fold_list)
        fl = [k for k in fl if k in keep]
        print(f"[info] fold subset -> {fl}")
    fl = [int(k) for k in fl]
    t0 = time.time()

    for k in fl:
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        Xa = Xr.iloc[tr_idx][feat_cols].copy()
        Xb = Xr.iloc[va_idx][feat_cols].copy()
        Xc = Xt[feat_cols].copy()
        ya, yb = y[tr_idx], y[va_idx]

        if args.pseudo_prefix:
            pp = pd.read_csv(C.ROOT / "external" / f"{args.pseudo_prefix}{k}.csv")
            id_pos = pd.Series(np.arange(len(Xc)), index=Xt[C.ID].to_numpy())
            pos = id_pos.loc[pp[C.ID].to_numpy()].to_numpy()
            Xp = Xc.iloc[pos]
            yp = pp[C.TARGET].to_numpy().astype(int)
            Xa = pd.concat([Xa, Xp], ignore_index=True)
            ya = np.concatenate([ya, yp])
            if k == fl[0]:
                print(f"   [fold-safe pseudo] +{len(pos)} rows for fold {k}", flush=True)
        elif args.pseudo:
            from scipy.stats import rankdata as _rd
            ps = pd.read_csv(C.SUBMISSIONS / f"{args.pseudo}.csv")
            sc = ps[C.TARGET].to_numpy()
            r = _rd(sc)
            n = len(sc)
            lo = r <= n * args.pseudo_frac
            hi = r > n * (1 - args.pseudo_frac)
            sel = lo | hi
            Xp = Xc[sel]
            yp = hi[sel].astype(int)
            Xa = pd.concat([Xa, Xp], ignore_index=True)
            ya = np.concatenate([ya, yp])
            if k == fl[0]:
                print(f"   [pseudo] +{sel.sum()} test rows ({100*sel.mean():.0f}%)", flush=True)

        enc = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=42)
        ea = enc.fit_transform(Xa[combos], ya)
        eb = enc.transform(Xb[combos])
        ec = enc.transform(Xc[combos])
        names = [f"_{c}TE" for c in combos]
        Xa[names] = ea; Xb[names] = eb; Xc[names] = ec
        te_names = names
        drop = ["Class_Type of Travel_Age_", "Flight Distance_Departure/Arrival time convenient_"]
        Xa = Xa.drop(columns=drop, errors="ignore")
        Xb = Xb.drop(columns=drop, errors="ignore")
        Xc = Xc.drop(columns=drop, errors="ignore")

        if Xog is not None:
            Xo = Xog[[c for c in Xc.columns if c in Xog.columns]].copy()
            eo = enc.transform(Xog[combos])
            Xo[names] = eo
            Xo = Xo[Xc.columns]
            # pd.concat silently demotes a category column to object when the two
            # sides carry different category sets, and pytabkit then treats it as
            # continuous. Align the categories first, then scrub residual NaN in
            # the genuinely numeric columns.
            for c in Xo.columns:
                if str(Xa[c].dtype) == "category":
                    Xo[c] = pd.Categorical(Xo[c], categories=Xa[c].cat.categories)
                elif Xo[c].isna().any():
                    Xo[c] = Xo[c].fillna(0.0)
            Xa = pd.concat([Xa, Xo], ignore_index=True)
            ya = np.concatenate([ya, yog])
            if k == fl[0]:
                print(f"   [add-orig] +{len(Xo)} real rows into the training context", flush=True)
                na = Xa.isna().sum()
                if na.sum():
                    print("   [debug] Xa 仍有 NaN:", dict(na[na > 0]), flush=True)

        vb = np.zeros(len(va_idx))
        for s in args.seeds:
            kw = dict(PARAMS, random_state=s, n_epochs=args.n_epochs, device="cuda")
            if args.plr_sigma is not None:
                kw["plr_sigma"] = args.plr_sigma
            if args.arch == "tabm":          # TabM has its own tuned defaults
                # Fixed-budget training: patience == n_epochs disables early stopping,
                # so the OOF metric is not selected on the fold being scored.
                kw = dict(random_state=s, device="cuda", verbosity=0,
                          n_epochs=args.n_epochs, patience=args.n_epochs)
            elif args.arch == "tabr":
                _pat = 8 if args.inner_val else args.n_epochs
                kw = dict(random_state=s, device="cuda", verbosity=0,
                          n_epochs=args.n_epochs, patience=_pat,
                          memory_efficient=True)
            elif args.arch in ("ftt", "mlp_plr"):
                # older pytabkit interfaces: max_epochs + es_patience
                _esp = 8 if args.inner_val else args.n_epochs
                kw = dict(random_state=s, device="cuda", verbosity=0,
                          max_epochs=args.n_epochs, es_patience=_esp)
            m = Cls(**kw)
            if args.inner_val:
                # internal split for early stopping; the scored fold stays unseen
                m.fit(Xa, ya)
            else:
                m.fit(Xa, ya, Xb, yb)
            vb += m.predict_proba(Xb)[:, 1] / len(args.seeds)
            test_pred += m.predict_proba(Xc)[:, 1] / (len(fl) * len(args.seeds))
            torch.cuda.empty_cache()
        oof[va_idx] = vb
        print(f"   fold {k}: {roc_auc_score(yb, vb):.6f}  ({time.time()-t0:.0f}s)", flush=True)
        # crash checkpoints: a restart costs at most the current fold
        pd.DataFrame({C.ID: Xr[C.ID], C.TARGET: oof, C.FOLD: folds}).to_csv(
            C.OOF / f"{args.name}_oof.csv", index=False)
        pd.DataFrame({C.ID: Xt[C.ID], C.TARGET: test_pred}).to_csv(
            C.SUBMISSIONS / f"{args.name}.csv", index=False)
        try:
            done = [int(f) for f in fl if (folds == f).sum() and oof[folds == f].any()]
            (C.LOGS / f"{args.name}_partial.json").write_text(json.dumps(
                dict(name=args.name, fold_list=fl, done_folds=done,
                     elapsed_s=round(time.time() - t0, 1)), indent=2))
        except Exception as exc:  # a checkpoint must never kill the training run
            print(f"   [warn] checkpoint failed: {type(exc).__name__}: {exc}", flush=True)

    mask = np.isin(folds, fl)
    auc = roc_auc_score(y[mask], oof[mask])
    print(f"[result] {args.name} OOF AUC = {auc:.6f}")
    pd.DataFrame({C.ID: Xr[C.ID], C.TARGET: oof, C.FOLD: folds}).to_csv(
        C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({C.ID: Xt[C.ID], C.TARGET: test_pred}).to_csv(
        C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(
        dict(name=args.name, oof_auc=auc, seeds=args.seeds, n_epochs=args.n_epochs,
             with_ours=args.with_ours, n_features=len(feat_cols) + len(te_names),
             fold_list=fl), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
