#!/usr/bin/env python3
"""Meta-learner zoo over the rank panel (skill M21: covariance-reducing diversity).

Panel = 9 blend components + top-K pool members by |stack weight| + optional
new-family members (RepLeafGBM / GANDALF-v2 / CatBoost meta ...).

Why this layer: the 10-10 evidence is that a *better partner* beats a *better
core* — `compmeta4` (LightGBM meta on 29 rank features) is stronger than the
core itself (nested mean-fold 0.9625541 vs 0.9624754) AND only rho 0.994, so it
can be blended at 55% dose. The diversity that pays is *meta-learner family*
diversity, not raw-feature diversity (RepLeaf/GANDALF on raw features sit
2e-3 below the core and can only take a 0-2% dose).

Usage:
    python src/meta_learner.py --name compmeta4_cat --learner cat --extra none
    python src/meta_learner.py --name compmeta7 --learner lgbm --extra repleaf_wide,gandalf_full
    python src/meta_learner.py --name meta_repleaf --learner repleaf --extra none --only-folds 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C

# 9 blend components used by every compmeta* variant to date.
COMP = {
    "sq3": ("oof/gpu_sq10_c03_gpu_oof.csv", "submissions/gpu_sq10_c03.csv"),
    "tanh": ("oof/gpu_tanh_c01_gpu_oof.csv", "submissions/gpu_tanh_c01.csv"),
    "lgbm2": ("oof/stack_lgbm2_member_oof.csv", "submissions/stack_lgbm2_member.csv"),
    "rank": ("oof/stack_rank_member_member_oof.csv", "submissions/stack_rank_member_member.csv"),
    "cube": ("oof/gpu_cube10_c01_gpu_oof.csv", "submissions/gpu_cube10_c01.csv"),
    "sq15": ("oof/gpu_sq15_c01_gpu_oof.csv", "submissions/gpu_sq15_c01.csv"),
    "loose": ("oof/clean292_member_member_oof.csv", "submissions/mega_clean331_c003.csv"),
    "lgbmrank": ("oof/stack_lgbmrank_member_oof.csv", "submissions/stack_lgbmrank_member.csv"),
    "compmeta": ("oof/compmeta_oof.csv", "submissions/compmeta.csv"),
}

BASE_LOG = "logs/stacklr_mega_clean331_c003.json"
# GANDALF-meta smoothing knobs (set by --gandalf-ens/--gandalf-epochs).
GANDALF_N_ENS = 3
GANDALF_EPOCHS = 40
# Reference for rho/gap reporting. `loose` is the clean-292 sklearn loose
# solver (public 0.96185) and has a saved OOF file; the blend_final core is a
# rank mixture of loose + two curvature stacks and has no standalone OOF file.
REF_OOF = "oof/clean292_member_member_oof.csv"


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def load_member(name: str, truth: pd.DataFrame, test_ids: np.ndarray):
    """Return (oof, test) aligned to train row order and test id order."""
    prov, m = name.split(":", 1)
    if prov == "ours":
        o = pd.read_csv(C.OOF / f"{m}_oof.csv")
        t = pd.read_csv(C.SUBMISSIONS / f"{m}.csv")
        oo = truth[["id"]].merge(o[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
        if "id" in t.columns:
            tt = pd.DataFrame({"id": test_ids}).merge(t[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
        else:
            tt = t["satisfaction"].to_numpy()
    else:
        oo = np.load(C.ROOT / "shared" / f"oof_{m}.npy")
        tt = np.load(C.ROOT / "shared" / f"test_{m}.npy")
    if len(oo) != len(truth) or len(tt) != len(test_ids):
        raise ValueError(f"length mismatch for {name}: {len(oo)}/{len(truth)} {len(tt)}/{len(test_ids)}")
    # partial-fold members leave NaN outside their folds -> neutral rank
    for arr in (oo, tt):
        bad = ~np.isfinite(arr)
        if bad.any():
            mid = np.nanmedian(arr)
            arr[bad] = mid if np.isfinite(mid) else 0.5
    return oo, tt


def rank01(a):
    return rankdata(a) / len(a)


def build_panel(comp_keys, topk, extras, truth, test_ids, panel_norm="global", folds=None):
    """panel_norm='folds' ranks every column inside each fold (OOF side) while the
    test side keeps a single global rank. This removes the per-fold scale
    mismatch that members get from per-fold early stopping, so the meta learner
    cannot key on fold identity -- the suspected cause of the OOF->LB gap."""
    names, O, T = [], [], []

    def norm_oof(v, nm):
        if panel_norm != "folds" or folds is None:
            return rank01(v)
        out = np.empty_like(v, dtype=float)
        for k in np.unique(folds):
            m = folds == k
            out[m] = rank01(v[m])
        return out
    for k in comp_keys:
        op, tp = COMP[k]
        O.append(norm_oof(pd.read_csv(C.ROOT / op)["satisfaction"].to_numpy(), k))
        T.append(rank01(pd.read_csv(C.ROOT / tp)["satisfaction"].to_numpy()))
        names.append(k)
    w = pd.Series(json.load(open(C.ROOT / BASE_LOG))["weights"])
    top = w.reindex(w.abs().sort_values(ascending=False).index).index.tolist()[:topk]
    for nm in top:
        oo, tt = load_member(nm, truth, test_ids)
        O.append(rank01(oo)); T.append(rank01(tt)); names.append(nm.split(":", 1)[1])
    for nm in extras:
        if nm == "core":
            from meta_mix import core_oof, core_test
            oo, tt = core_oof(truth), core_test(test_ids)
        else:
            oo, tt = load_member(f"ours:{nm}", truth, test_ids)
        O.append(norm_oof(oo, nm)); T.append(rank01(tt)); names.append(nm)
    return np.column_stack(O), np.column_stack(T), names


def make_learner(kind, seed, n_feat):
    """Return a fresh estimator for one seed."""
    if kind == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=700, learning_rate=0.02, num_leaves=15,
                                  min_child_samples=1000, feature_fraction=0.4,
                                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0,
                                  n_jobs=12, verbose=-1, random_state=seed)
    if kind == "lgbm_deep":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.02, num_leaves=31,
                                  min_child_samples=500, feature_fraction=0.6,
                                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=30.0,
                                  n_jobs=12, verbose=-1, random_state=seed)
    if kind == "lgbm_dart":
        import lightgbm as lgb
        return lgb.LGBMClassifier(boosting_type="dart", n_estimators=700, learning_rate=0.05,
                                  num_leaves=15, min_child_samples=1000, feature_fraction=0.4,
                                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0,
                                  n_jobs=12, verbose=-1, random_state=seed)
    if kind == "et":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(n_estimators=400, max_features=0.4,
                                    min_samples_leaf=50, n_jobs=12, random_state=seed)
    if kind == "cat":
        import catboost as cb
        return cb.CatBoostClassifier(iterations=1500, learning_rate=0.03, depth=6,
                                     l2_leaf_reg=10.0, eval_metric="AUC", verbose=0,
                                     random_seed=seed, thread_count=8,
                                     task_type="GPU", devices="0", gpu_ram_part=0.2)
    if kind == "cat_deep":
        import catboost as cb
        return cb.CatBoostClassifier(iterations=2000, learning_rate=0.05, depth=8,
                                     l2_leaf_reg=30.0, eval_metric="AUC", verbose=0,
                                     random_seed=seed, thread_count=8,
                                     task_type="GPU", devices="0", gpu_ram_part=0.2)
    if kind == "repleaf":
        from repleafgbm import RepLeafClassifier
        return RepLeafClassifier(n_estimators=600, learning_rate=0.05, num_leaves=64,
                                 min_samples_leaf=50, leaf_model="embedded_linear",
                                 encoder="torch_plr",
                                 encoder_params={"device": "cuda", "random_state": seed},
                                 freeze_encoder=True, max_leaf_emb_dim=64,
                                 leaf_reduction="none", l2_leaf=5.0, max_bins=256,
                                 split_backend="cuda", device="cuda", random_state=seed,
                                 verbose=0, eval_metric="auc", early_stopping_rounds=50)
    if kind == "gandalf":
        from masamlp import MasaClassifier
        return MasaClassifier(model="gandalf", eval_metric="auc", early_stopping_rounds=15,
                              n_epochs=GANDALF_EPOCHS, batch_size="auto", device="auto", amp="auto",
                              num_embedding="plr", n_ens=GANDALF_N_ENS, learning_rate=0.003,
                              share_training_batches=True, random_state=seed, verbose=0)
    if kind in ("resnet", "mlp"):
        # Same "smooth neural" bucket as GANDALF (the family that transfers on LB)
        # but a different architecture -> a decorrelated third endpoint.
        from masamlp import MasaClassifier
        return MasaClassifier(model=kind, eval_metric="auc", early_stopping_rounds=15,
                              n_epochs=GANDALF_EPOCHS, batch_size="auto", device="auto", amp="auto",
                              num_embedding="plr", n_ens=GANDALF_N_ENS, learning_rate=0.003,
                              share_training_batches=True, random_state=seed, verbose=0)
    raise ValueError(kind)


def fit_predict(est, kind, Xtr, ytr, Xva, yva, Xte, seed, es_mode="val"):
    """Neural members need an early-stopping set.

    es_mode="val"   : stop on the outer validation fold (protocol used by every
                      earlier repleaf/masamlp run -- optimistic in level).
    es_mode="inner" : stop on a 12% slice carved out of the training folds
                      (honest; the outer fold is never seen during fitting).
    es_mode="none"  : no early stopping, fixed epoch/tree budget.
    """
    if kind in ("repleaf", "gandalf", "resnet", "mlp"):
        if es_mode == "inner":
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(ytr))
            n_in = max(1000, int(0.12 * len(idx)))
            i_tr, i_es = idx[n_in:], idx[:n_in]
            est.fit(Xtr[i_tr], ytr[i_tr], eval_set=[(Xtr[i_es], ytr[i_es])])
        elif es_mode == "none":
            est.fit(Xtr, ytr)
        else:
            est.fit(Xtr, ytr, eval_set=[(Xva, yva)])
    else:
        est.fit(Xtr, ytr)
    return est.predict_proba(Xva)[:, 1], est.predict_proba(Xte)[:, 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--learner", default="lgbm",
                    choices=["lgbm", "lgbm_deep", "lgbm_dart", "et", "cat", "cat_deep",
                             "repleaf", "gandalf", "resnet", "mlp"])
    ap.add_argument("--comp", nargs="*", default=list(COMP))
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 42, 202])
    ap.add_argument("--only-folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--es-mode", default="val", choices=["val", "inner", "none"],
                    help="early-stopping source for neural members (see fit_predict)")
    ap.add_argument("--gandalf-ens", type=int, default=None,
                    help="GANDALF internal ensemble size (default 3); bigger = smoother/more transferable")
    ap.add_argument("--gandalf-epochs", type=int, default=None, help="GANDALF epochs (default 40)")
    ap.add_argument("--panel-norm", default="global", choices=["global", "folds"],
                    help="'folds': rank every panel column inside each fold before training "
                         "the meta learner (removes per-fold scale artefacts -> better transfer)")
    ap.add_argument("--fold-file", default="train_folds.csv")
    args = ap.parse_args()
    global GANDALF_N_ENS, GANDALF_EPOCHS
    if args.gandalf_ens:
        GANDALF_N_ENS = args.gandalf_ens
    if args.gandalf_epochs:
        GANDALF_EPOCHS = args.gandalf_epochs

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / args.fold_file, usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    Xo, Xt, names = build_panel(args.comp, args.topk, args.extra, truth, test_ids,
                                panel_norm=args.panel_norm, folds=folds)
    print(f"[info] {args.name}: panel {Xo.shape} norm={args.panel_norm} features={names}", flush=True)

    oof = np.zeros(len(y)); test = np.zeros(len(Xt))
    nested, done = [], []
    t0 = time.time()
    for k in args.only_folds:
        tr, va = folds != k, folds == k
        v = np.zeros(int(va.sum()))
        for s in args.seeds:
            est = make_learner(args.learner, s, Xo.shape[1])
            pv, pt = fit_predict(est, args.learner, Xo[tr], y[tr], Xo[va], y[va], Xt, s, args.es_mode)
            v += pv / len(args.seeds)
            test += pt / (len(args.seeds) * len(args.only_folds))
        oof[va] = v
        nested.append(float(roc_auc_score(y[va], v))); done.append(k)
        print(f"   fold {k}: {nested[-1]:.7f}  ({time.time()-t0:.0f}s)", flush=True)

    mask = np.isin(folds, done)
    pooled = float(roc_auc_score(y[mask], oof[mask]))
    print(f"[result] {args.name} ({args.learner}) nested mean-fold {np.mean(nested):.7f} | pooled {pooled:.7f}")

    ref = pd.read_csv(C.ROOT / REF_OOF)
    ref_oof = truth[["id"]].merge(ref[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
    rho = float(np.corrcoef(rank01(ref_oof[mask]), rank01(oof[mask]))[0, 1])
    rho_c4, gap_c4 = None, None
    if (C.OOF / "compmeta4_oof.csv").exists():
        c4 = pd.read_csv(C.OOF / "compmeta4_oof.csv")
        c4_oof = truth[["id"]].merge(c4[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
        rho_c4 = float(np.corrcoef(rank01(c4_oof[mask]), rank01(oof[mask]))[0, 1])
        gap_c4 = float(pooled - roc_auc_score(y[mask], c4_oof[mask]))
        print(f"[vs compmeta4] rho(rank)={rho_c4:.4f}  pooled gap={gap_c4:+.2e}")
    gap = float(pooled - roc_auc_score(y[mask], ref_oof[mask]))
    print(f"[vs loose] rho(rank)={rho:.4f}  pooled gap={gap:+.2e}  loose pooled={roc_auc_score(y[mask], ref_oof[mask]):.7f}")

    pd.DataFrame({"id": truth["id"], "satisfaction": oof, "fold": folds}).to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, "satisfaction": test}).to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(dict(
        name=args.name, learner=args.learner, features=names, seeds=args.seeds, es_mode=args.es_mode,
        folds=done, nested=float(np.mean(nested)), nested_folds=nested, pooled=pooled,
        rho_loose=rho, gap_loose=gap, rho_compmeta4=rho_c4, gap_compmeta4=gap_c4), indent=2))
    print(f"[saved] oof/{args.name}_oof.csv  submissions/{args.name}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
