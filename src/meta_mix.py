#!/usr/bin/env python3
"""Rank-space mixture builder for meta-learner partners.

Two modes:
  dose   : core + w*partner for a grid of doses (uses the dose law: a partner
           that is both strong and orthogonal can take a large dose).
  search : nested weight search over N components (weights fitted on 4 folds,
           scored on the held-out fold), then a final full-OOF fit that writes
           the candidate. Never touches the public LB.

The core is reconstructed exactly (rank corr 1.0 with submissions/blend_final.csv):
    core = 0.5*loose + 0.25*sq1 + 0.25*sq2   (OOF AUC 0.9624754)

    python src/meta_mix.py --mode dose --name c5 --partner metarepleaf31 --doses 0.2 0.3 0.4 0.5 0.6
    python src/meta_mix.py --mode search --name soup --components core catmeta29 metarepleaf31 metagandalf31
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C

CORE_PARTS = [
    (0.50, "oof/clean292_member_member_oof.csv", "submissions/mega_clean331_c003.csv"),
    (0.25, "oof/gpu_sq10_c01_gpu_oof.csv", "submissions/gpu_sq10_c01.csv"),
    (0.25, "oof/gpu_sq10_c02_gpu_oof.csv", "submissions/gpu_sq10_c02.csv"),
]


def r01(a):
    return rankdata(a) / len(a)


def load_oof(name: str, truth: pd.DataFrame) -> np.ndarray:
    d = pd.read_csv(C.OOF / f"{name}_oof.csv")
    return truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()


def load_test(name: str, test_ids: np.ndarray) -> np.ndarray:
    d = pd.read_csv(C.SUBMISSIONS / f"{name}.csv")
    if "id" in d.columns:
        return pd.DataFrame({"id": test_ids}).merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
    return d["satisfaction"].to_numpy()


def core_oof(truth: pd.DataFrame) -> np.ndarray:
    parts = []
    for w, op, _ in CORE_PARTS:
        d = pd.read_csv(C.ROOT / op)
        o = truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
        parts.append(w * r01(o))
    return r01(np.sum(parts, axis=0))


def core_test(test_ids: np.ndarray) -> np.ndarray:
    parts = [w * r01(pd.read_csv(C.ROOT / t)["satisfaction"].to_numpy()) for w, _, t in CORE_PARTS]
    return r01(sum(parts))


def get_component(name: str, truth, test_ids):
    if name == "core":
        return core_oof(truth), core_test(test_ids)
    return load_oof(name, truth), load_test(name, test_ids)


def search(M, y, iters=150, alpha=0.35, seed=0, rounds=6, step=0.05):
    n = M.shape[1]
    rng = np.random.default_rng(seed)
    best_w = np.ones(n) / n
    best = roc_auc_score(y, M @ best_w)
    for _ in range(iters):
        w = rng.dirichlet(np.full(n, alpha))
        a = roc_auc_score(y, M @ w)
        if a > best:
            best, best_w = a, w
    for _ in range(rounds):
        improved = False
        for i in range(n):
            for d in (+step, -step):
                w = best_w.copy(); w[i] = max(0.0, w[i] + d)
                if w.sum() <= 0:
                    continue
                w /= w.sum()
                a = roc_auc_score(y, M @ w)
                if a > best + 1e-9:
                    best, best_w, improved = a, w, True
        if not improved:
            break
    return best_w, best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="dose", choices=["dose", "search"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--partner", default=None, help="dose mode: partner component name")
    ap.add_argument("--doses", nargs="*", type=float, default=[0.3, 0.5, 0.6, 0.7])
    ap.add_argument("--components", nargs="*", default=[], help="search mode: component names ('core' allowed)")
    ap.add_argument("--only-folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--search-seed", type=int, default=0)
    ap.add_argument("--norm", default="global", choices=["global", "folds"],
                    help="'global': rank the whole OOF column (legacy). "
                         "'folds': rank inside each fold, which removes the per-fold "
                         "scale mismatch that NN members get from per-fold early stopping "
                         "(their pooled AUC then matches their fold-mean AUC).")
    ap.add_argument("--blender", default="simplex", choices=["simplex", "lr"],
                    help="'simplex': non-negative weights (legacy). "
                         "'lr': standardized logistic regression on the rank columns, "
                         "which may use negative coefficients (skill I20.2: 换融合层).")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    if args.mode == "dose":
        assert args.partner, "--partner required in dose mode"
        co, ct = get_component("core", truth, test_ids)
        po, pt = get_component(args.partner, truth, test_ids)
        rows = []
        for d in [0.0] + list(args.doses):
            mo = r01((1 - d) * r01(co) + d * r01(po))
            nested = []
            for k in args.only_folds:
                m = folds != k
                # dose picked on other folds, applied to fold k (honest re-selection)
                best_d, best_a = 0.0, roc_auc_score(y[m], co[m])
                for dd in np.arange(0.05, 0.96, 0.05):
                    a = roc_auc_score(y[m], r01((1 - dd) * r01(co[m]) + dd * r01(po[m])))
                    if a > best_a:
                        best_a, best_d = a, dd
                nested.append(roc_auc_score(y[folds == k], r01((1 - best_d) * r01(co[folds == k]) + best_d * r01(po[folds == k]))))
            auc = roc_auc_score(y, mo)
            rows.append((d, auc, float(np.mean(nested))))
            print(f"[dose {d:.2f}] pooled OOF {auc:.7f} | nested(re-picked dose) {np.mean(nested):.7f}")
            if d > 0:
                mt = r01((1 - d) * r01(ct) + d * r01(pt))
                pd.DataFrame({"id": test_ids, "satisfaction": mt}).to_csv(C.SUBMISSIONS / f"{args.name}_d{int(round(d*100)):02d}.csv", index=False)
        best = max(rows, key=lambda r: r[1])
        print(f"[result] best pooled dose {best[0]:.2f} OOF {best[1]:.7f} (nested {best[2]:.7f})")
        (C.LOGS / f"metamix_{args.name}.json").write_text(json.dumps(
            dict(mode="dose", partner=args.partner, curve=[dict(dose=d, oof=a, nested=n) for d, a, n in rows]), indent=2))
        return 0

    names = args.components
    O, T = [], []
    def norm_oof(v: np.ndarray) -> np.ndarray:
        if args.norm == "global" or len(np.unique(folds)) < 2:
            return r01(v)
        out = np.empty_like(v, dtype=float)
        for k in np.unique(folds):
            m = folds == k
            out[m] = r01(v[m])
        return out
    for nm in names:
        o, t = get_component(nm, truth, test_ids)
        o = np.nan_to_num(o, nan=0.5)
        O.append(norm_oof(o)); T.append(r01(np.nan_to_num(t, nan=0.5)))
        print(f"[info] {nm:22s} pooled OOF {roc_auc_score(y, O[-1]):.7f}  rho(core) {np.corrcoef(O[0], O[-1])[0,1]:.4f}")
    M, MT = np.column_stack(O), np.column_stack(T)

    nested_scores = []
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def fit_lr(X, yy):
        sc = StandardScaler().fit(X)
        lr = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
        lr.fit(sc.transform(X), yy)
        coef = lr.coef_.ravel() / sc.scale_  # back to raw-column scale
        return coef, lr, sc

    for k in args.only_folds:
        tr, va = folds != k, folds == k
        if args.blender == "lr":
            coef, lr, sc = fit_lr(M[tr], y[tr])
            nested_scores.append(roc_auc_score(y[va], sc.transform(M[va]) @ lr.coef_.ravel()))
        else:
            w, _ = search(M[tr], y[tr], iters=args.iters, seed=args.search_seed)
            nested_scores.append(roc_auc_score(y[va], M[va] @ w))
    # paired SE vs the core alone
    core_aucs = [roc_auc_score(y[folds == k], M[folds == k][:, 0]) for k in args.only_folds]
    diff = np.array(nested_scores) - np.array(core_aucs)
    se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
    print(f"[nested] blend {np.mean(nested_scores):.7f} vs core {np.mean(core_aucs):.7f} -> "
          f"{diff.mean():+.2e} (SE {se:.2e}, {diff.mean()/se if se else float('nan'):.2f} SE, {(diff>0).sum()}/{len(diff)} folds+)")

    if args.blender == "lr":
        coef, lr, sc = fit_lr(M, y)
        w = coef
        best = roc_auc_score(y, sc.transform(M) @ lr.coef_.ravel())
        print("[weights]", {n: round(float(x), 3) for n, x in zip(names, w) if abs(x) > 1e-3})
        mu, sd = M.mean(0), M.std(0) + 1e-12
        MTs = (MT - mu) / sd
        mt = r01(MTs @ w)
    else:
        w, best = search(M, y, iters=args.iters, seed=args.search_seed)
        print("[weights]", {n: round(float(x), 3) for n, x in zip(names, w) if x > 1e-3})
        mt = r01(MT @ w)
    pd.DataFrame({"id": test_ids, "satisfaction": mt}).to_csv(C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"metamix_{args.name}.json").write_text(json.dumps(dict(
        mode="search", components=names, weights=w.tolist(), oof_auc=float(best),
        nested=float(np.mean(nested_scores)), core_nested=float(np.mean(core_aucs)),
        nested_gain=float(diff.mean()), nested_se=float(se)), indent=2))
    print(f"[saved] submissions/{args.name}.csv  OOF {best:.7f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
