#!/usr/bin/env python3
"""Family-wise regularised linear stack (public-frontier idea, ported to our pool).

goodpjw2008's Part-11 notebook reports that in a 245-member LR stack, giving each
*model family* its own L2 penalty (TabPFN 1/9, foundation models 1/2.25, everyone
else 1) adds +3..+7e-6 nested CV on three fold seeds.  For an L2 logistic
regression, a group penalty lambda_g is exactly a column scaling of sqrt(1/lambda_g),
so we re-fit our loose stack (logit space, no standardisation) on scaled columns
and compare nested CV against the unscaled baseline.

    python src/stack_famreg.py --log logs/stacklr_mega_clean331_c003.json --C 0.003
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from stack_lr import load_members

FAMILY_PATTERNS = [
    ("pfn", r"pfn|tabpfn|tabicl|tabfm"),
    ("foundation", r"kumo|limix|exaone|mitra|causilo|tfm"),
    ("nn", r"mlp|resnet|danet|tabr|tabm|grn|lnn|gandalf|realm|deepfm|knn|fm_"),
    ("lgb", r"lgb|lightgbm"),
    ("cat", r"cat|catboost"),
    ("xgb", r"xgb|xgboost"),
    ("hgb", r"hgb|hist"),
    ("tree", r"\brf|et_|extra|randfor"),
]


def family_of(name: str) -> str:
    low = name.lower()
    for fam, pat in FAMILY_PATTERNS:
        if re.search(pat, low):
            return fam
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/stacklr_mega_clean331_c003.json")
    ap.add_argument("--C", type=float, default=0.003)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--out", default=None, help="write submission with the best scheme")
    ap.add_argument("--pfn-scales", default="1,2,3,4")
    ap.add_argument("--fnd-scales", default="1,1.5,2")
    args = ap.parse_args()

    log = json.load(open(C.ROOT / args.log))
    members = log["members"]
    ours = [m.split(":", 1)[1] for m in members if m.startswith("ours:")]
    pub = [m.split(":", 1)[1] for m in members if m.startswith("pub:")]
    names, Xo, Xt, y, folds, test_ids = load_members(ours, pub, space="logit")
    fams = np.array([family_of(n) for n in names])
    print("[info] families: " + ", ".join(f"{k}={int((fams == k).sum())}"
                                          for k in sorted(set(fams))))

    def nested(scale_of) -> tuple[float, list[float], np.ndarray]:
        s = np.array([scale_of(f) for f in fams])
        Zo, Zt = Xo * s, Xt * s
        pred = np.zeros(len(y))
        fold_aucs = []
        for k in sorted(np.unique(folds)):
            tr, te = folds != k, folds == k
            clf = LogisticRegression(C=args.C, max_iter=args.max_iter, tol=1e-4)
            clf.fit(Zo[tr], y[tr])
            pred[te] = clf.decision_function(Zo[te])
            fold_aucs.append(float(roc_auc_score(y[te], pred[te])))
        return float(np.mean(fold_aucs)), fold_aucs, pred

    base, base_folds, base_pred = nested(lambda f: 1.0)
    print(f"[baseline] C={args.C} nested {base:.7f} folds={[round(x, 6) for x in base_folds]}")

    best = (base, None)
    for ps in [float(x) for x in args.pfn_scales.split(",")]:
        for fs in [float(x) for x in args.fnd_scales.split(",")]:
            if ps == 1.0 and fs == 1.0:
                continue
            auc, fold_aucs, pred = nested(lambda f, ps=ps, fs=fs: ps if f == "pfn" else (fs if f == "foundation" else 1.0))
            d = auc - base
            pos = sum(1 for a, b in zip(fold_aucs, base_folds) if a > b)
            print(f"[scheme] pfn x{ps:<3} foundation x{fs:<3} nested {auc:.7f}  delta {d:+.7f}  folds+ {pos}/5")
            if auc > best[0]:
                best = (auc, (ps, fs), pred, fold_aucs)

    if best[1] is not None:
        ps, fs = best[1]
        print(f"[best] pfn x{ps} foundation x{fs} -> nested {best[0]:.7f} ({(best[0]-base):+.7f})")
    else:
        print("[best] no scheme beat the baseline")

    if args.out:
        ps, fs = best[1] if best[1] else (1.0, 1.0)
        s = np.array([ps if f == "pfn" else (fs if f == "foundation" else 1.0) for f in fams])
        clf = LogisticRegression(C=args.C, max_iter=args.max_iter, tol=1e-4)
        clf.fit(Xo * s, y)
        raw = clf.decision_function(Xt * s)
        from scipy.stats import rankdata
        sub = rankdata(raw) / len(raw)
        pd.DataFrame({"id": test_ids, "satisfaction": sub}).to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
        pd.DataFrame({"id": pd.read_csv(C.INPUT / "train.csv", usecols=["id"])["id"],
                      "satisfaction": best[2] if best[1] else base_pred,
                      "fold": folds}).to_csv(C.OOF / f"{args.out}_oof.csv", index=False)
        (C.LOGS / f"{args.out}.json").write_text(json.dumps(
            dict(name=args.out, C=args.C, nested=best[0], baseline=base,
                 scales=dict(pfn=ps, foundation=fs)), indent=2))
        print(f"[saved] submissions/{args.out}.csv + oof/{args.out}_oof.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
