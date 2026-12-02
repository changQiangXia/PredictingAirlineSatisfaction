#!/usr/bin/env python3
"""Kumo-Tabular zero-shot probe: raw vs Deotte-9 vs our feature matrix.

Runs through the official `structured-data-models` API.  torch 2.5.1 lacks
`get_per_process_memory_fraction`; we patch it (the only incompatibility seen).

    PYTHONPATH=/root/autodl-tmp/sdm_pkg python src/kumo_probe.py --features raw --ctx 100000 --query 50000
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import s6e10_common as C

if not hasattr(torch.cuda, "get_per_process_memory_fraction"):
    torch.cuda.get_per_process_memory_fraction = lambda device=None: 1.0


def build(features: str) -> pd.DataFrame:
    tr = pd.read_csv(C.INPUT / "train.csv")
    te = pd.read_csv(C.INPUT / "test.csv")
    tr["target"] = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int)
    if features == "raw":
        cols = [c for c in te.columns if c != C.ID]
        df = tr[cols + ["target"]].copy()
    elif features == "fe9":
        cols = [c for c in te.columns if c != C.ID]
        full = pd.concat([tr[cols], te[cols]], ignore_index=True)
        num = full.copy()
        for c in ["Class", "Type of Travel", "Customer Type"]:
            num[c] = num[c].astype("category").cat.codes
        for src in ["Class", "Type of Travel", "Customer Type", "Age", "Online boarding",
                    "Inflight wifi service"]:
            full[f"fe_fd_{src}"] = num.groupby("Flight Distance")[src].transform("mean")
        full["fe_fd_cnt"] = num["Flight Distance"].map(num["Flight Distance"].value_counts())
        df = full.iloc[: len(tr)].copy()
        df["target"] = tr["target"].to_numpy()
    elif features == "ours":
        nn = pd.read_parquet(C.ROOT / "nn_features_train.parquet")
        cols = [c for c in nn.columns if c not in ("id", "fold", "satisfaction")]
        df = nn[cols].copy()
        for c in df.columns:
            if str(df[c].dtype) == "category":
                df[c] = df[c].astype(str)
        df["target"] = tr["target"].to_numpy()
    else:
        raise SystemExit(features)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="raw", choices=["raw", "fe9", "ours"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=100_000)
    ap.add_argument("--query", type=int, default=50_000)
    ap.add_argument("--n-est", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--size", default="large", choices=["small", "medium", "large"])
    args = ap.parse_args()

    import sdm

    df = build(args.features)
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=[C.FOLD])[C.FOLD].to_numpy()
    rng = np.random.default_rng(0)
    a = np.where(folds != args.fold)[0]
    b = np.where(folds == args.fold)[0]
    if args.ctx and len(a) > args.ctx:
        a = rng.choice(a, args.ctx, replace=False)
    if args.query and len(b) > args.query:
        b = rng.choice(b, args.query, replace=False)
    sub = df.iloc[np.r_[a, b]].reset_index(drop=True)
    print(f"[info] {args.features}: ctx {len(a):,} + query {len(b):,}, {df.shape[1]-1} features", flush=True)

    t = time.time()
    table = sdm.TableTensor.from_pandas(df=sub, stypes=sdm.infer_stypes(sub, overrides={"target": "categorical"}),
                                        device="cuda")
    model = sdm.models.KumoTabular(task="classification", size=args.size, device="cuda")
    # KV-cache path: fit once on the context, then predict query rows in chunks
    model.fit(x=table[: len(a)].drop_columns("target"), y=table[: len(a), "target"], num_estimators=args.n_est)
    parts = []
    for i in range(0, len(b), args.chunk):
        d = model.predict(table[len(a) + i: len(a) + i + args.chunk].drop_columns("target")).to_pandas()
        col = "1" if "1" in d.columns else d.columns[0]
        parts.append(d[col].to_numpy())
    prob = np.concatenate(parts)
    model.clear()
    y = sub["target"].to_numpy()[len(a):]
    print(f"[result] {args.features} fold {args.fold}: AUC {roc_auc_score(y, prob):.6f} "
          f"({(time.time()-t)/60:.1f} min, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
