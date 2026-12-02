"""Linear stacker over mixed private + public OOF members.

Playground S6E8 consensus: the winning combiners were all low-degree linear
models (LR / Ridge / rank average) rather than nonlinear stacking. This fits a
logistic regression on member logits, with a proper nested split: weights are
fitted on four folds and scored on the held-out fold, so the reported AUC is
not the search surface.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def load_members(ours, public, space="logit", fold_file="train_folds.csv"):
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()

    oof, test, names = [], [], []
    for r in ours:
        p = C.OOF / f"{r}_oof.csv"
        if not p.exists():
            print(f"[skip] ours:{r}")
            continue
        d = pd.read_csv(p)
        o = truth[[C.ID]].merge(d[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
        t = pd.read_csv(C.SUBMISSIONS / f"{r}.csv")[C.TARGET].to_numpy()
        oof.append(o); test.append(t); names.append(f"ours:{r}")
    for m in public:
        o = np.load(C.ROOT / "shared" / f"oof_{m}.npy")
        t = np.load(C.ROOT / "shared" / f"test_{m}.npy")
        oof.append(o); test.append(t); names.append(f"pub:{m}")

    def logit(p, eps=1e-6):
        p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
        return np.log(p / (1 - p))

    if space == "rank":
        from scipy.stats import rankdata as _rd
        Xo = np.column_stack([_rd(o) / len(o) for o in oof])
        Xt = np.column_stack([_rd(t) / len(t) for t in test])
    else:
        Xo = np.column_stack([logit(o) for o in oof])
        Xt = np.column_stack([logit(t) for t in test])
    return names, Xo, Xt, y, folds, test_ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", nargs="*", default=[])
    ap.add_argument("--public", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--standardize", action="store_true", default=True)
    ap.add_argument("--stacker", default="lr", choices=["lr", "lgbm"])
    ap.add_argument("--space", default="logit", choices=["logit", "rank"])
    ap.add_argument("--tol", type=float, default=1e-4,
                    help="lbfgs tolerance; looser -> stops earlier -> smaller weights")
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--test-mean-folds", action="store_true",
                    help="submit the mean of the per-fold models' test scores "
                         "(Deotte recipe) instead of one full-data refit")
    ap.add_argument("--emit-member", action="store_true",
                    help="also write sigmoid(nested OOF) / sigmoid(test) as a reusable baseline member")
    ap.add_argument("--emit-fold-pseudo", default=None,
                    help="write external/<prefix><k>.csv fold-safe stack pseudo-labels for test rows")
    ap.add_argument("--pseudo-thr", type=float, default=0.95)
    ap.add_argument("--fold-file", default="train_folds.csv",
                    help="fold definition for the nested weight fitting (also used by --emit-fold-pseudo)")
    args = ap.parse_args()

    names, Xo, Xt, y, folds, test_ids = load_members(args.ours, args.public, args.space, args.fold_file)
    print(f"[info] members={len(names)}")
    print("[info] single-member OOF AUC:")
    for i, n in enumerate(sorted(range(len(names)), key=lambda i: -roc_auc_score(y, Xo[:, i]))):
        print(f"   {names[n]:<34} {roc_auc_score(y, Xo[:, n]):.6f}")

    mu, sd = Xo.mean(0), Xo.std(0) + 1e-9
    Zo, Zt = (Xo - mu) / sd, (Xt - mu) / sd

    def make_clf():
        if args.stacker == "lr":
            return LogisticRegression(C=args.C, max_iter=args.max_iter, tol=args.tol)
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=16, min_child_samples=2000,
            feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
            n_jobs=10, verbose=-1, random_state=42)

    def score(clf, Z):
        return clf.decision_function(Z) if hasattr(clf, "decision_function") else clf.predict_proba(Z)[:, 1]

    nested = []
    nested_scores = np.zeros(len(y))
    fold_test_scores = np.zeros(len(test_ids))
    for k in sorted(np.unique(folds)):
        tr_m, te_m = folds != k, folds == k
        clf = make_clf()
        clf.fit(Zo[tr_m], y[tr_m])
        s = score(clf, Zo[te_m])
        nested_scores[te_m] = s
        nested.append(roc_auc_score(y[te_m], s))
        fold_test_scores += score(clf, Zt) / len(np.unique(folds))
    nested_auc = float(np.mean(nested))
    print(f"[result] NESTED LR-stack AUC = {nested_auc:.6f}  folds={[round(s,6) for s in nested]}")
    if args.test_mean_folds:
        print(f"[info] test = mean of {len(np.unique(folds))} fold models "
              f"(corr with full-refit would be checked separately)")

    if args.emit_fold_pseudo:
        sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        for k in sorted(np.unique(folds)):
            tr_m = folds != k
            clf = make_clf()
            clf.fit(Zo[tr_m], y[tr_m])
            p = sig(score(clf, Zt))
            keep = (p > args.pseudo_thr) | (p < 1 - args.pseudo_thr)
            pd.DataFrame({C.ID: test_ids[keep], C.TARGET: (p[keep] > 0.5).astype(int),
                          "_score": p[keep]}).to_csv(
                C.ROOT / "external" / f"{args.emit_fold_pseudo}{k}.csv", index=False)
            print(f"[info] fold {k} stack-teacher pseudo: {int(keep.sum())} test rows", flush=True)

    clf = make_clf()
    clf.fit(Zo, y)
    in_sample = roc_auc_score(y, score(clf, Zo))
    print(f"[info] in-sample LR-stack AUC = {in_sample:.6f} (optimistic)")

    if hasattr(clf, "coef_"):
        w = pd.Series(clf.coef_[0], index=names).sort_values(ascending=False)
        for n, v in w.items():
            if abs(v) > 1e-3:
                print(f"   {n:<34} {v:+.4f}")
    else:
        w = pd.Series(np.zeros(len(names)), index=names)

    test_score = fold_test_scores if args.test_mean_folds else score(clf, Zt)
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(test_score) / len(test_score)}) \
        .to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    if args.emit_member:
        sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        train_ids = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID])[C.ID].to_numpy()
        pd.DataFrame({C.ID: train_ids, C.TARGET: sig(nested_scores), C.FOLD: folds}).to_csv(
            C.OOF / f"{args.out}_member_oof.csv", index=False)
        pd.DataFrame({C.ID: test_ids, C.TARGET: sig(test_score)}).to_csv(
            C.SUBMISSIONS / f"{args.out}_member.csv", index=False)
        print(f"[info] wrote member files: oof/{args.out}_member_oof.csv + submissions/{args.out}_member.csv")
    print(f"[info] wrote submissions/{args.out}.csv")
    (C.LOGS / f"stacklr_{args.out}.json").write_text(json.dumps(
        dict(members=names, nested_auc=nested_auc, in_sample=in_sample,
             nested_folds=[float(v) for v in nested], weights=w.to_dict()),
        indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
