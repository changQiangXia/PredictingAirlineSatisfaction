#!/usr/bin/env python3
"""Post-stack guarded micro-correction (public intel: kozykappa V7/V8,
hitarthjain0 "Exact Strong Stack + Guarded Residual").

The protected baseline (our LB-best stack) is reproduced unchanged. A candidate
signal (najiama Blend 04, or its 04->02 rank bridge) is allowed to move the
final ranking only by the part that is ORTHOGONAL to the baseline, and only by a
tiny multiple beta selected with a strict guard:

  * pooled OOF AUC must improve;
  * at least 4/5 meta folds must improve;
  * the worst fold must not lose more than `--worst-tol`.

Otherwise the exact baseline submission is kept.

Requires the baseline's nested OOF vector: run stack_lr/stack_from_log once with
`--emit-member` (writes oof/<stack>_member_oof.csv + submissions/<stack>_member.csv).

Usage:
    python src/guarded_residual.py --oof oof/clean292_member_member_oof.csv \
        --base-test submissions/clean292_member_member.csv \
        --signal nj_nj04 --out residual_nj04 --fold-file train_folds.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def pct_rank(x: np.ndarray) -> np.ndarray:
    return rankdata(x, method="average") / len(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True, help="baseline nested OOF csv (id,satisfaction)")
    ap.add_argument("--base-test", required=True, help="baseline test csv (id,satisfaction)")
    ap.add_argument("--signal", required=True, help="shared member name for the candidate signal")
    ap.add_argument("--signal-test", default=None, help="test vector name (defaults to --signal)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--betas", nargs="*", type=float,
                    default=[0.005, 0.01, 0.02, 0.04, 0.08, 0.15])
    ap.add_argument("--worst-tol", type=float, default=-5e-6)
    ap.add_argument("--write-if-fail", action="store_true",
                    help="still write the corrected submission when the guard fails")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()

    base_oof = truth[[C.ID]].merge(pd.read_csv(args.oof)[[C.ID, C.TARGET]], on=C.ID,
                                   how="left")[C.TARGET].to_numpy()
    base_test = pd.read_csv(args.base_test)[C.TARGET].to_numpy()
    sig_oof = np.load(C.ROOT / "shared" / f"oof_{args.signal}.npy")
    sig_test = np.load(C.ROOT / "shared" / f"test_{args.signal_test or args.signal}.npy")
    assert len(base_oof) == len(y) and len(sig_oof) == len(y)
    assert len(base_test) == len(test_ids) == len(sig_test)

    rb, rb_t = pct_rank(base_oof), pct_rank(base_test)
    rs, rs_t = pct_rank(sig_oof), pct_rank(sig_test)

    # orthogonal part of the signal w.r.t. the baseline (fit on OOF, applied to test)
    cb = np.cov(rb, rs)
    beta_proj = cb[0, 1] / cb[0, 0]
    res = rs - beta_proj * (rb - rb.mean()) - rs.mean() + rs.mean()
    res_t = rs_t - beta_proj * (rb_t - rb.mean()) - rs_t.mean() + rs.mean()
    res = (res - res.mean()) / res.std()
    res_t = (res_t - res_t.mean()) / res_t.std()

    def folds_auc(s: np.ndarray) -> np.ndarray:
        return np.array([roc_auc_score(y[folds == k], s[folds == k]) for k in np.unique(folds)])

    base_auc = roc_auc_score(y, rb)
    base_f = folds_auc(rb)
    print(f"[info] baseline OOF AUC {base_auc:.7f} | signal {args.signal} rank corr {np.corrcoef(rb, rs)[0,1]:+.4f}")
    rows = []
    for b in args.betas:
        s = rb + b * res
        f = folds_auc(s)
        gain = roc_auc_score(y, s) - base_auc
        fd = f - base_f
        rows.append(dict(beta=b, auc=roc_auc_score(y, s), gain=gain,
                         pos=int((fd > 0).sum()), med=float(np.median(fd)), worst=float(fd.min())))
        print(f"   beta={b:<6} gain={gain*1e5:+7.2f}e-5  folds+={int((fd>0).sum())}/5  worst={fd.min()*1e5:+6.2f}e-5")

    ok = [r for r in rows if r["gain"] > 0 and r["pos"] >= 4 and r["worst"] > args.worst_tol]
    ok.sort(key=lambda r: r["beta"])
    chosen = ok[0] if ok else None
    if chosen is None:
        print("[result] no correction passed the guard -> keeping the exact baseline")
        final_test = base_test
        tag = "baseline"
    else:
        print(f"[result] guard PASS at beta={chosen['beta']} (gain {chosen['gain']*1e5:+.2f}e-5, "
              f"folds+ {chosen['pos']}/5, worst {chosen['worst']*1e5:+.2f}e-5)")
        final_test = rb_t + chosen["beta"] * res_t
        tag = f"beta{chosen['beta']}"
    pd.DataFrame({C.ID: test_ids, C.TARGET: pd.Series(final_test).rank(pct=True).to_numpy()}) \
        .to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"residual_{args.out}.json").write_text(json.dumps(
        dict(base=args.oof, signal=args.signal, betas=args.betas, rows=rows,
             chosen=chosen, tag=tag), indent=2, default=str))
    print(f"[info] wrote submissions/{args.out}.csv ({tag})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
