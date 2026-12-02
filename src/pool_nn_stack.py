#!/usr/bin/env python3
"""Pool-level NEURAL stacker: 292 member ranks -> ResNet/GANDALF (masamlp).

Every meta learner we have built so far sits on the 29-column *panel*
(9 blend components + top-20 members + optional extras). The pool itself
(292 members) has only ever been combined by a linear LR / GBDT.

This is a structurally new family at the pool level: a neural network that sees
the whole member matrix. Per the only LB-validated mechanism of this session
("inject a structurally different strong solution at a small dose into a
LB-verified anchor"), a strong + decorrelated version of it is exactly the kind
of thing that can still move the public score.

    python src/pool_nn_stack.py --name poolNN_resnet --model resnet --epochs 30 --ens 1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from stack_fnorm import load_members


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="resnet")
    ap.add_argument("--learner", default="nn", choices=["nn", "cat"],
                    help="nn = masamlp ResNet/GANDALF over the member matrix; "
                         "cat = CatBoost GPU ordered boosting over the member matrix")
    ap.add_argument("--features", default="rank",
                    choices=["rank", "logit", "both", "rank_auc", "rowrank", "dev"],
                    help="rank = uniform ranks (v1); logit = raw member logits "
                         "(keeps magnitude/confidence info, cf. the raw-anchor finding); "
                         "both = concatenated; rank_auc = rank + the member's own OOF AUC as a "
                         "second channel (breaks the permutation symmetry so the net can learn to "
                         "trust high-AUC members); rowrank = per-ROW ranking of the member columns "
                         "(how each member compares with the others for that sample); "
                         "dev = each member's rank minus the row mean of all member ranks "
                         "(deviation-from-consensus view)"
                         "(how each member compares with the others for that sample)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--ens", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds-seed", type=int, default=None,
                    help="if set, re-partition the TRAIN rows with StratifiedKFold(random_state=this) "
                         "instead of using input/train_folds.csv. Each row is still predicted by a "
                         "model that never saw it (honest OOF), but the partition differs -> the "
                         "family's errors decorrelate from every model trained on the standard split "
                         "(this is the cheapest rho-reducer we have).")
    ap.add_argument("--member-log", default="logs/stacklr_mega_clean331_c003.json")
    ap.add_argument("--npz-dir", default=None,
                    help="if set, read members from *.npz files (keys 'oof' and 'test') in this "
                         "directory instead of the clean-292 log. Used for newly published external "
                         "OOF libraries (e.g. the sachith7 stack library) -> a genuinely different "
                         "member view for the soup.")
    ap.add_argument("--npz-append", type=int, default=0,
                    help="with --npz-dir: append this many top pool members BEFORE the npz members "
                         "(instead of replacing the pool)")
    ap.add_argument("--top-members", type=int, default=None,
                    help="use only the N members with the largest |stack weight| "
                         "(subset view: different information set -> another low-rho family)")
    ap.add_argument("--name-filter", default=None,
                    help="keep only members whose name contains this substring "
                         "(semantic family view, e.g. 'tfm', 'realmlp', 'pfn') -> a genuinely "
                         "different information partition, which is what keeps rho low")
    ap.add_argument("--exclude-filter", default=None, help="drop members whose name contains this substring")
    ap.add_argument("--random-subset", type=int, default=None,
                    help="keep this many members chosen at random (with --subset-seed) -> a view "
                         "that is decorrelated from the weight-ranked subsets by construction")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--member-order", default="weight", choices=["weight", "auc"],
                    help="how --top-members picks the subset: 'weight' = |stack weight|, "
                         "'auc' = each member's own OOF AUC")
    ap.add_argument("--objective", default=None,
                    help="masamlp objective name (default: binary logistic). "
                         "e.g. 'SquaredError' (Brier-like) or 'Huber' -> a different loss "
                         "-> another error profile for the soup")
    ap.add_argument("--extra-pred", default=None,
                    help="name of a submission whose OOF/test ranks are appended as ONE extra input "
                         "column (boosting view: the net sees the current best solution and can learn "
                         "to correct it -> a genuinely new information path)")
    ap.add_argument("--sample-weight", default=None, choices=["hard", "easy"],
                    help="weight training rows by the uncertainty of --weight-source's OOF rank: "
                         "'hard' up-weights rows the teacher is unsure about (w ~ 1-|2r-1|), "
                         "'easy' up-weights the confident rows")
    ap.add_argument("--weight-source", default=None, help="submission name that provides the weights")
    ap.add_argument("--diverse-subset", type=int, default=None,
                    help="cluster the members by OOF rank correlation and keep the N highest-weight "
                         "members per cluster (a maximally diverse subset; a different information "
                         "selection than --top-members)")
    ap.add_argument("--clusters", type=int, default=6, help="number of correlation clusters")
    ap.add_argument("--pool-size", type=int, default=150, help="candidate pool for clustering")
    ap.add_argument("--pseudo", default=None,
                    help="name of a submission to use as the PSEUDO-LABEL TEACHER for the test rows "
                         "(submissions/<name>.csv). Confident test rows are added to every fold's "
                         "TRAINING set only (never to the validation fold) -> a new information axis.")
    ap.add_argument("--pseudo-conf", type=float, default=0.10,
                    help="keep test rows whose teacher rank is <= this (label 0) or >= 1-this (label 1)")
    ap.add_argument("--pseudo-cap", type=int, default=60000, help="max pseudo rows per class")
    ap.add_argument("--pseudo-soft", action="store_true",
                    help="use the teacher's RANK as a soft target (float in [0,1]) for the pseudo "
                         "rows instead of hard 0/1 labels; pair with --objective squared_error")
    ap.add_argument("--pseudo2", default=None,
                    help="optional SECOND teacher; keep only test rows where both teachers are "
                         "confident AND agree (consensus pseudo-labels -> cleaner signal)")
    ap.add_argument("--extra-cols", default=None,
                    help="comma-separated RAW feature columns appended to the member matrix "
                         "(context-aware gating view: the net can learn segment-specific member "
                         "weighting instead of a single global weight vector). Numeric columns are "
                         "z-scored on train, categorical columns are ordinal-coded and scaled.")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    if args.folds_seed is None:
        folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    else:
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.folds_seed)
        folds = np.zeros(len(y), dtype=int)
        for i, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
            folds[va] = i
        print(f"[info] re-partitioned folds with seed {args.folds_seed}", flush=True)
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()
    _log = json.load(open(C.ROOT / args.member_log))
    names = _log["members"]
    NPZ = None
    if args.npz_dir:
        NPZ = {}
        for p in sorted(glob.glob(os.path.join(args.npz_dir, "*.npz"))):
            z = np.load(p)
            if "oof" not in z or "test" not in z:
                continue
            if len(z["oof"]) != len(y) or len(z["test"]) != len(test_ids):
                continue
            NPZ[os.path.basename(p)[:-4]] = (z["oof"], z["test"])
        names = list(NPZ)
        print(f"[info] npz member view '{args.npz_dir}': {len(names)} members", flush=True)
        if args.npz_append:
            base_names = [n for n in _log["members"]
                          if "boost" not in n.lower() and (C.SUBMISSIONS / f"{n.split(':',1)[1]}.csv").exists()]
            w_all = pd.Series(_log["weights"], index=_log["members"]).abs()
            base_names.sort(key=lambda n: -w_all.get(n, 0.0))
            names = base_names[: args.npz_append] + names
            print(f"[info] appended view: {args.npz_append} pool members + {len(NPZ)} npz members "
                  f"= {len(names)} columns", flush=True)
    if args.name_filter:
        names = [n for n in names if args.name_filter in n]
        print(f"[info] name filter '{args.name_filter}': {len(names)} members", flush=True)
    if args.exclude_filter:
        names = [n for n in names if args.exclude_filter not in n]
        print(f"[info] exclude '{args.exclude_filter}': {len(names)} members", flush=True)
    if args.top_members and NPZ is None:
        if args.member_order == "auc":
            from sklearn.metrics import roc_auc_score as _auc
            _truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
            _y = _truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
            scores = {}
            for nm in names:
                prov, m = nm.split(":", 1)
                if prov == "ours":
                    d = pd.read_csv(C.OOF / f"{m}_oof.csv")
                    v = _truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
                else:
                    v = np.load(C.ROOT / "shared" / f"oof_{m}.npy")
                v = np.nan_to_num(v, nan=0.5)
                scores[nm] = _auc(_y, v)
            w = pd.Series(scores).sort_values(ascending=False)
            print(f"[info] ordering members by single-member OOF AUC (best {w.iloc[0]:.6f})", flush=True)
        else:
            w = pd.Series(_log["weights"], index=names).abs().sort_values(ascending=False)
        names = w.index.tolist()[: args.top_members]
        print(f"[info] subset view: top {len(names)} members by {args.member_order}", flush=True)
    if args.random_subset and NPZ is None:
        rng = np.random.default_rng(args.subset_seed)
        idx = rng.choice(len(names), size=min(args.random_subset, len(names)), replace=False)
        names = [names[i] for i in sorted(idx)]
        print(f"[info] random subset view: {len(names)} members (seed {args.subset_seed})", flush=True)
    if args.diverse_subset and NPZ is None:
        w_all = pd.Series(_log["weights"], index=_log["members"]).abs()
        pool = w_all.reindex(names).dropna().sort_values(ascending=False).index.tolist()[: args.pool_size]
        # build the OOF rank matrix for the candidate pool, then correlate
        _truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
        cols = []
        for nm in pool:
            prov, m = nm.split(":", 1)
            if prov == "ours":
                d = pd.read_csv(C.OOF / f"{m}_oof.csv")
                v = _truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
            else:
                v = np.load(C.ROOT / "shared" / f"oof_{m}.npy")
            _v = np.nan_to_num(v, nan=0.5)
            cols.append(rankdata(_v) / len(_v))
        M = np.column_stack(cols).astype(np.float32)
        corr = np.corrcoef(M, rowvar=False)
        from sklearn.cluster import AgglomerativeClustering
        lab = AgglomerativeClustering(n_clusters=args.clusters, metric="precomputed", linkage="average").fit_predict(1 - corr)
        keep = []
        for c in np.unique(lab):
            members = [pool[i] for i in np.where(lab == c)[0]]
            members.sort(key=lambda nm: -w_all.get(nm, 0.0))
            keep += members[: args.diverse_subset]
        names = [nm for nm in _log["members"] if nm in set(keep)]
        print(f"[info] diverse subset: {args.clusters} clusters -> {len(names)} members "
              f"(<= {args.diverse_subset} per cluster)", flush=True)
    if NPZ is None:
        oo, tt = load_members(names, truth, test_ids)
    else:
        oo = [NPZ[n][0] for n in names]
        tt = [NPZ[n][1] for n in names]
    print(f"[info] {args.name}: pool {len(names)} members", flush=True)

    def rank01(a):
        return rankdata(a) / len(a)

    def logit(p):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    member_auc = None
    if args.features == "rank_auc":
        from sklearn.metrics import roc_auc_score as _auc
        member_auc = {}
        for nm, v in zip(names, oo):
            vv = np.nan_to_num(v, nan=0.5)
            member_auc[nm] = _auc(y, vv)
        print(f"[info] rank_auc: per-member OOF AUC range "
              f"{min(member_auc.values()):.5f}-{max(member_auc.values()):.5f}", flush=True)

    def feats(vals, nm=None, train_stats=None):
        if args.features == "rank":
            return rank01(vals)
        z = logit(vals)
        if args.features == "logit":
            return z
        if args.features == "rank_auc":
            a = np.full(len(vals), member_auc[nm], dtype=np.float64)
            return np.stack([rank01(vals), a], axis=1)
        return np.stack([rank01(vals), z], axis=1)

    Xo = np.column_stack([feats(v, nm) for v, nm in zip(oo, names)]).astype(np.float32)
    Xt = np.column_stack([feats(v, nm) for v, nm in zip(tt, names)]).astype(np.float32)
    if args.features == "rowrank":
        # replace the column-wise representation with a row-wise one
        def row_rank(M):
            R = np.argsort(np.argsort(M, axis=1), axis=1).astype(np.float32)
            return R / R.shape[1]
        Xo = row_rank(Xo)
        Xt = row_rank(Xt)
        print("[info] rowrank: features re-ranked within each row", flush=True)
    if args.features == "dev":
        # member rank minus the row mean of all member ranks (deviation-from-consensus)
        Xo = (Xo - Xo.mean(axis=1, keepdims=True)).astype(np.float32)
        Xt = (Xt - Xt.mean(axis=1, keepdims=True)).astype(np.float32)
        print("[info] dev: features are deviations from the row mean rank", flush=True)
    if args.extra_pred:
        _truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
        _d = pd.read_csv(C.OOF / f"{args.extra_pred}_oof.csv")
        _o = _truth[["id"]].merge(_d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
        _o = np.nan_to_num(_o, nan=0.5)
        _sub = pd.read_csv(C.SUBMISSIONS / f"{args.extra_pred}.csv")
        if "id" in _sub.columns:
            _sub = pd.DataFrame({"id": test_ids}).merge(_sub[["id", "satisfaction"]], on="id", how="left")
        _t = _sub["satisfaction"].to_numpy()
        eo = np.empty_like(_o, dtype=float); et = rank01(_t)
        for k in np.unique(folds):
            m = folds == k
            eo[m] = rank01(_o[m])
        Xo = np.column_stack([Xo, eo]).astype(np.float32)
        Xt = np.column_stack([Xt, et]).astype(np.float32)
        print(f"[info] extra-pred column appended: {args.extra_pred} "
              f"(rho with itself obviously 1.0; this is the boosting view)", flush=True)

    if args.extra_cols:
        cols = [c.strip() for c in args.extra_cols.split(",") if c.strip()]
        tr_raw = pd.read_csv(C.INPUT / "train.csv", usecols=cols)
        te_raw = pd.read_csv(C.INPUT / "test.csv", usecols=cols)
        extra_o, extra_t = [], []
        for c in cols:
            a, b = tr_raw[c], te_raw[c]
            if pd.api.types.is_numeric_dtype(a) and a.nunique() > 12:
                mu, sd = float(a.mean()), float(a.std() + 1e-9)
                extra_o.append(((a - mu) / sd).to_numpy(dtype=np.float32))
                extra_t.append(((b - mu) / sd).to_numpy(dtype=np.float32))
            else:
                a, b = a.astype(str), b.astype(str)
                cats = sorted(set(a) | set(b))
                mp = {v: i / max(1, len(cats) - 1) for i, v in enumerate(cats)}
                extra_o.append(a.map(mp).to_numpy(dtype=np.float32))
                extra_t.append(b.map(mp).to_numpy(dtype=np.float32))
                print(f"[info] extra col '{c}': {len(cats)} categories ordinal-coded", flush=True)
        Xo = np.column_stack([Xo] + extra_o).astype(np.float32)
        Xt = np.column_stack([Xt] + extra_t).astype(np.float32)
        print(f"[info] extra-cols appended: {cols} -> {Xo.shape[1]} columns total", flush=True)

    # -------- optional transductive pseudo-labelling teacher ------------
    Xp = None; yp = None
    if args.pseudo:
        sub = pd.read_csv(C.SUBMISSIONS / f"{args.pseudo}.csv")
        if "id" in sub.columns:
            sub = pd.DataFrame({"id": test_ids}).merge(sub[["id", "satisfaction"]], on="id", how="left")
        r = rank01(sub["satisfaction"].to_numpy())
        if args.pseudo2:
            sub2 = pd.read_csv(C.SUBMISSIONS / f"{args.pseudo2}.csv")
            if "id" in sub2.columns:
                sub2 = pd.DataFrame({"id": test_ids}).merge(sub2[["id", "satisfaction"]], on="id", how="left")
            r2 = rank01(sub2["satisfaction"].to_numpy())
            agree = (r - 0.5) * (r2 - 0.5) > 0
            r = np.where(agree, r, 0.5)  # disagreeing rows become neutral -> excluded from both tails
            print(f"[info] consensus with '{args.pseudo2}': {int(agree.sum())} agreeing rows", flush=True)
        keep0 = np.where(r <= args.pseudo_conf)[0]
        keep1 = np.where(r >= 1 - args.pseudo_conf)[0]
        rng = np.random.default_rng(args.seed)
        keep0 = rng.choice(keep0, size=min(len(keep0), args.pseudo_cap), replace=False)
        keep1 = rng.choice(keep1, size=min(len(keep1), args.pseudo_cap), replace=False)
        idx = np.concatenate([keep0, keep1])
        Xp = Xt[idx]
        if args.pseudo_soft:
            yp = r[idx].astype(np.float64)      # soft target = teacher rank
            print(f"[info] soft pseudo-labels: target range {yp.min():.4f}-{yp.max():.4f}", flush=True)
        else:
            yp = np.concatenate([np.zeros(len(keep0), dtype=int), np.ones(len(keep1), dtype=int)])
        print(f"[info] pseudo teacher '{args.pseudo}': {len(keep0)} neg + {len(keep1)} pos test rows "
              f"(conf {args.pseudo_conf})", flush=True)

    W = None
    if args.sample_weight:
        src = args.weight_source or args.extra_pred or args.pseudo
        _d = pd.read_csv(C.OOF / f"{src}_oof.csv")
        _o = truth[["id"]].merge(_d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
        _o = np.nan_to_num(_o, nan=0.5)
        r = np.empty_like(_o, dtype=float)
        for k in np.unique(folds):
            m = folds == k
            r[m] = rank01(_o[m])
        conf = np.abs(2 * r - 1)                       # 1 = teacher certain, 0 = teacher unsure
        W = (1 - conf) if args.sample_weight == "hard" else conf
        W = 0.25 + 0.75 * W                            # keep every row in play
        print(f"[info] sample weights from '{src}': mode={args.sample_weight} "
              f"mean={W.mean():.3f} min={W.min():.3f} max={W.max():.3f}", flush=True)

    oof = np.zeros(len(y)); test = np.zeros(len(Xt)); nested = []
    t0 = time.time()
    for k in args.folds:
        tr, va = folds != k, folds == k
        Xtr, ytr = (Xo[tr], y[tr]) if Xp is None else (np.vstack([Xo[tr], Xp]), np.concatenate([y[tr], yp]))
        if args.learner == "cat":
            import catboost as cb
            clf = cb.CatBoostClassifier(iterations=1200, learning_rate=0.05, depth=6,
                                        l2_leaf_reg=10.0, eval_metric="AUC", verbose=0,
                                        random_seed=args.seed, thread_count=8,
                                        task_type="GPU", devices="0", gpu_ram_part=0.2)
            clf.fit(Xtr, ytr)
        else:
            from masamlp import MasaClassifier
            clf = MasaClassifier(model=args.model, eval_metric="auc", early_stopping_rounds=10,
                                 n_epochs=args.epochs, batch_size="auto", device="auto", amp="auto",
                                 num_embedding=None, n_ens=args.ens, learning_rate=args.lr,
                                 share_training_batches=True, random_state=args.seed, verbose=0,
                                 **({"objective": args.objective} if args.objective else {}))
            if W is None:
                clf.fit(Xtr, ytr, eval_set=[(Xo[va], y[va])])
            else:
                sw = W[tr] if Xp is None else np.concatenate([W[tr], np.ones(len(yp), dtype=float)])
                clf.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xo[va], y[va])])
        oof[va] = clf.predict_proba(Xo[va])[:, 1]
        test += clf.predict_proba(Xt)[:, 1] / len(args.folds)
        nested.append(float(roc_auc_score(y[va], oof[va])))
        print(f"   fold {k}: {nested[-1]:.7f}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"[result] {args.name} nested mean-fold {np.mean(nested):.7f}")
    pd.DataFrame({"id": truth["id"], "satisfaction": oof, "fold": folds}).to_csv(C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({"id": test_ids, "satisfaction": rank01(test)}).to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(
        dict(name=args.name, model=args.model, n_members=len(names), nested=float(np.mean(nested)),
             nested_folds=nested), indent=2))
    print(f"[saved] oof/{args.name}_oof.csv  submissions/{args.name}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
