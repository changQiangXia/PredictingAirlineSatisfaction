#!/usr/bin/env python3
"""GPU logistic-regression stacker (same protocol as stack_lr, ~50x faster fits).

    python src/stack_gpu.py --base logs/stacklr_mega_c0.03.json --out mega_c003_gpu --C 0.03
    python src/stack_gpu.py --ours a b --public c d --out name --C 0.03 [--fold-file train_folds10.csv]

Members are standardised on GPU; the L2 logistic objective is minimised with
torch.optim.LBFGS (full batch). Reported nested CV uses exactly the stack_lr
protocol so numbers are comparable.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", nargs="*", default=[])
    ap.add_argument("--public", nargs="*", default=[])
    ap.add_argument("--base", default=None, help="stacklr_*.json to reuse as the member list")
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.03)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--drop-chunked", action="store_true",
                    help="drop members whose OOF column is >1%% exact zeros (fold-chunked artifacts)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--meta-seed", type=int, default=0,
                    help="if >0, build meta folds with this seed instead of the members' own folds "
                         "(decoupled validation, as in goodpjw2008's meta-stack)")
    ap.add_argument("--test-mean-folds", action="store_true",
                    help="test prediction = mean of the fold models (cdeotte's bagged stacker) "
                         "instead of a full-data refit")
    ap.add_argument("--emit-oof", action="store_true",
                    help="write the per-row nested OOF logits to oof/<out>_gpu_oof.csv")
    args = ap.parse_args()

    ours, public = list(args.ours), list(args.public)
    if args.base:
        log = json.loads((C.ROOT / args.base).read_text())
        ours = [m.split(":", 1)[1] for m in log["members"] if m.startswith("ours:")] + ours
        public = [m.split(":", 1)[1] for m in log["members"] if m.startswith("pub:")] + public

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    if args.meta_seed > 0:
        from sklearn.model_selection import StratifiedKFold
        folds = np.full(len(y), -1, np.int16)
        for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.meta_seed)
                                    .split(np.zeros(len(y)), y)):
            folds[va] = k
        print(f"[info] decoupled meta folds: 5-fold seed {args.meta_seed}")
    else:
        folds = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()

    def logit(p):
        p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    oof_cols, test_cols, names = [], [], []
    for r in ours:
        d = pd.read_csv(C.OOF / f"{r}_oof.csv")
        o = truth[[C.ID]].merge(d[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
        t = pd.read_csv(C.SUBMISSIONS / f"{r}.csv")[C.TARGET].to_numpy()
        if args.drop_chunked and (o == 0).mean() > 0.01:
            print(f"[skip] ours:{r} ({(o==0).mean():.0%} zeros)")
            continue
        oof_cols.append(logit(o)); test_cols.append(logit(t)); names.append(f"ours:{r}")
    for m in public:
        col = np.load(C.ROOT / "shared" / f"oof_{m}.npy")
        if args.drop_chunked and (col == 0).mean() > 0.01:
            print(f"[skip] pub:{m} ({(col==0).mean():.0%} zeros)")
            continue
        oof_cols.append(logit(col))
        test_cols.append(logit(np.load(C.ROOT / "shared" / f"test_{m}.npy")))
        names.append(f"pub:{m}")
    print(f"[info] members={len(names)}", flush=True)

    dt = np.float32 if args.dtype == "float32" else np.float64
    Xo = np.column_stack(oof_cols).astype(dt)
    Xt = np.column_stack(test_cols).astype(dt)
    mu, sd = Xo.mean(0), Xo.std(0) + 1e-9
    Xo = (Xo - mu) / sd
    Xt = (Xt - mu) / sd

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xo_t = torch.from_numpy(Xo).to(device)
    Xt_t = torch.from_numpy(Xt).to(device)
    y_t = torch.from_numpy(y.astype(dt)).to(device)
    lam = 1.0 / (args.C * len(y))

    def fit(rows_mask=None):
        Xf = Xo_t if rows_mask is None else Xo_t[rows_mask]
        yf = y_t if rows_mask is None else y_t[rows_mask]
        w = torch.zeros(Xf.shape[1], device=device, dtype=Xf.dtype, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=args.max_iter, history_size=10,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = Xf @ w
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yf) + 0.5 * lam * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return w.detach()

    nested, nested_folds = [], []
    for k in sorted(np.unique(folds)):
        t0 = time.time()
        tr = np.where(folds != k)[0]
        te = np.where(folds == k)[0]
        w = fit(torch.from_numpy(tr).to(device))
        s = (Xo_t[torch.from_numpy(te).to(device)] @ w).cpu().numpy()
        nested_folds.append(float(roc_auc_score(y[te], s)))
        nested.append(s)
        print(f"   fold {k}: {nested_folds[-1]:.6f}  ({time.time()-t0:.0f}s)", flush=True)
    nested_auc = float(np.mean(nested_folds))
    print(f"[result] NESTED GPU-stack AUC = {nested_auc:.6f} folds={[round(v,6) for v in nested_folds]}")
    if args.emit_oof:
        oof_vec = np.empty(len(y))
        for k, s in zip(sorted(np.unique(folds)), nested):
            oof_vec[folds == k] = s
        train_ids = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID])[C.ID].to_numpy()
        pd.DataFrame({C.ID: train_ids, C.TARGET: oof_vec, C.FOLD: folds}).to_csv(
            C.OOF / f"{args.out}_gpu_oof.csv", index=False)
        print(f"[info] wrote oof/{args.out}_gpu_oof.csv (nested OOF logits)", flush=True)

    if args.test_mean_folds:
        test_score = np.zeros(Xt.shape[0], dtype=np.float64)
        fold_ws = []
        for k in sorted(np.unique(folds)):
            tr = np.where(folds != k)[0]
            wk = fit(torch.from_numpy(tr).to(device)).cpu().numpy()
            fold_ws.append(wk)
            test_score += Xt @ wk / len(np.unique(folds))
        w_full = np.mean(fold_ws, axis=0)
        print("[info] test prediction = mean of fold models")
    else:
        w_full = fit().cpu().numpy()
        test_score = Xt @ w_full
    pd.DataFrame({C.ID: test_ids, C.TARGET: rankdata(test_score) / len(test_score)}).to_csv(
        C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"stackgpu_{args.out}.json").write_text(json.dumps(
        dict(members=names, nested_auc=nested_auc, nested_folds=nested_folds,
             weights=dict(zip(names, w_full.tolist()))), indent=2))
    print(f"[info] wrote submissions/{args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
