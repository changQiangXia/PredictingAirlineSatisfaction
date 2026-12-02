#!/usr/bin/env python3
"""Fine-grained weight search over pre-fitted candidates (OOF AUC objective).

Random Dirichlet restarts + coordinate refinement, all scored on the OOF ranks
only. Weights are written out with the resulting submission.

    python src/blend_opt.py --out blend_opt --iters 200
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C

POOL = {
    "loose":   ("submissions/mega_clean331_c003.csv", "oof/clean292_member_member_oof.csv"),
    "conv_base": ("submissions/gpu_single_clean292.csv", "oof/gpu_single_clean292_gpu_oof.csv"),
    "sq1":     ("submissions/gpu_sq10_c01.csv", "oof/gpu_sq10_c01_gpu_oof.csv"),
    "sq2":     ("submissions/gpu_sq10_c02.csv", "oof/gpu_sq10_c02_gpu_oof.csv"),
    "sq15":    ("submissions/gpu_sq15_c01.csv", "oof/gpu_sq15_c01_gpu_oof.csv"),
    "ix05":    ("submissions/gpu_ix10_c005.csv", "oof/gpu_ix10_c005_gpu_oof.csv"),
    "ix03":    ("submissions/gpu_ix8_c003.csv", "oof/gpu_ix8_c003_gpu_oof.csv"),
    "ixsq":    ("submissions/gpu_ix10sq10_c005.csv", "oof/gpu_ix10sq10_c005_gpu_oof.csv"),
    "lgbm":    ("submissions/stack_lgbm_member_member.csv", "oof/stack_lgbm_member_member_oof.csv"),
    "rank":    ("submissions/stack_rank_member_member.csv", "oof/stack_rank_member_member_oof.csv"),
    "dirty323": ("submissions/gpu_dirty323.csv", "oof/gpu_dirty323_gpu_oof.csv"),
    "meta7":   ("submissions/gpu_meta7.csv", "oof/gpu_meta7_gpu_oof.csv"),
    "bagged5": ("submissions/bagged5_avg.csv", "oof/bagged5_avg_oof.csv"),
    "meta13":  ("submissions/gpu_meta13.csv", "oof/gpu_meta13_gpu_oof.csv"),
    "meta21":  ("submissions/gpu_meta21.csv", "oof/gpu_meta21_gpu_oof.csv"),
    "sq3":     ("submissions/gpu_sq10_c03.csv", "oof/gpu_sq10_c03_gpu_oof.csv"),
    "droptop5": ("submissions/gpu_droptop5.csv", "oof/gpu_droptop5_gpu_oof.csv"),
    "lgbm2":   ("submissions/stack_lgbm2_member.csv", "oof/stack_lgbm2_member_oof.csv"),
    "lgbm3":   ("submissions/stack_lgbm3_member.csv", "oof/stack_lgbm3_member_oof.csv"),
    "tpf15x3": ("submissions/gpu_clean293_tpf15x3.csv", "oof/gpu_clean293_tpf15x3_gpu_oof.csv"),
    "gandalf": ("submissions/gandalf5.csv", "oof/gandalf5_oof.csv"),
    "compmeta": ("submissions/compmeta.csv", "oof/compmeta_oof.csv"),
    "lgbmrank": ("submissions/stack_lgbmrank_member.csv", "oof/stack_lgbmrank_member_oof.csv"),
    "compmeta2": ("submissions/compmeta2.csv", "oof/compmeta2_oof.csv"),


    "yk":      ("submissions/gpu_clean293_yk.csv", "oof/gpu_clean293_yk_gpu_oof.csv"),

    "abs10":   ("submissions/gpu_abs10_c01.csv", "oof/gpu_abs10_c01_gpu_oof.csv"),
    "cube10":  ("submissions/gpu_cube10_c01.csv", "oof/gpu_cube10_c01_gpu_oof.csv"),
    "relup": ("submissions/gpu_relup_c01.csv", "oof/gpu_relup_c01_gpu_oof.csv"),
    "relun": ("submissions/gpu_relun_c01.csv", "oof/gpu_relun_c01_gpu_oof.csv"),
    "sgnsq": ("submissions/gpu_sgnsq_c01.csv", "oof/gpu_sgnsq_c01_gpu_oof.csv"),
    "tanh": ("submissions/gpu_tanh_c01.csv", "oof/gpu_tanh_c01_gpu_oof.csv"),
    "rankz": ("submissions/gpu_rankz_c01.csv", "oof/gpu_rankz_c01_gpu_oof.csv"),


}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    y = pd.read_csv(C.INPUT / "train.csv", usecols=[C.TARGET])[C.TARGET] \
        .astype(str).str.lower().eq("true").astype(int).to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    names, O, T = [], [], []
    for k, (tp, op) in POOL.items():
        if not (os.path.exists(C.ROOT / tp) and os.path.exists(C.ROOT / op)):
            continue
        o = pd.read_csv(C.ROOT / op)[C.TARGET].to_numpy()
        t = pd.read_csv(C.ROOT / tp)[C.TARGET].to_numpy()
        names.append(k)
        O.append(rankdata(o) / len(o))
        T.append(rankdata(t) / len(t))
        print(f"[info] {k:10s} OOF {roc_auc_score(y, O[-1]):.7f}")
    M = np.column_stack(O)
    n = len(names)

    rng = np.random.default_rng(args.seed)
    best_w = np.ones(n) / n
    best = roc_auc_score(y, M @ best_w)
    for it in range(args.iters):
        w = rng.dirichlet(np.full(n, args.alpha))
        a = roc_auc_score(y, M @ w)
        if a > best:
            best, best_w = a, w
    print(f"[info] random search best OOF {best:.7f}")

    step = 0.05
    for rnd in range(6):
        improved = False
        for i in range(n):
            for d in (+step, -step):
                w = best_w.copy()
                w[i] = max(0.0, w[i] + d)
                s = w.sum()
                if s <= 0:
                    continue
                w /= s
                a = roc_auc_score(y, M @ w)
                if a > best + 1e-9:
                    best, best_w, improved = a, w, True
        print(f"  refine round {rnd+1}: OOF {best:.7f}")
        if not improved:
            break

    print("[result] weights:")
    for k, w in sorted(zip(names, best_w), key=lambda x: -x[1]):
        if w > 1e-3:
            print(f"   {k:10s} {w:.3f}")
    print(f"[result] blend OOF AUC = {best:.7f}")
    test_blend = sum(w * t for w, t in zip(best_w, T))
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(test_blend) / len(test_blend)}) \
        .to_csv(C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"blendopt_{args.out}.json").write_text(json.dumps(
        dict(components=names, weights=best_w.tolist(), oof_auc=best), indent=2))
    print(f"[info] wrote submissions/{args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
