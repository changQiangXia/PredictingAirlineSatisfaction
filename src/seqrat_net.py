#!/usr/bin/env python3
"""Sequence view of the 13 service ratings (GRU over rating tokens).

Motivation: S6E5's quant analysis showed the most orthogonal members (GRU/FFM/
BART, Spearman ~0.85) contributed the largest stack gains. Our pool has no
sequence model at all, so this adds a genuinely new direction.

    python src/seqrat_net.py --name seqrat --seeds 42 7 --fold-file train_folds.csv
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import s6e10_common as C


class SeqRatNet(nn.Module):
    def __init__(self, n_ratings=13, emb=8, hidden=64, ctx_dim=8, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(6, emb)          # ratings are 0..5
        self.gru = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, 32), nn.SiLU(), nn.Dropout(drop))
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + 32, 64), nn.SiLU(), nn.Dropout(drop), nn.Linear(64, 1)
        )

    def forward(self, r, ctx):
        e = self.emb(r)                          # B x 13 x emb
        h, _ = self.gru(e)                       # B x 13 x 2H
        h = h.max(dim=1).values                  # max-pool over tokens
        return self.head(torch.cat([h, self.ctx(ctx)], dim=1)).squeeze(1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="seqrat")
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 7])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--fold-file", default="train_folds.csv")
    args = ap.parse_args()

    tr, te = C.load_raw()
    y = tr[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    R = [c for c in C.RATINGS if c in tr.columns]
    ctx_cols = [c for c in ["age", "flight_distance", "departure_delay_in_minutes",
                            "arrival_delay_in_minutes"] if c in tr.columns]
    cat_cols = [c for c in ["class", "type_of_travel", "customer_type", "gender"] if c in tr.columns]

    def build(df):
        r = df[R].fillna(0).clip(0, 5).to_numpy(np.int64)
        num = df[ctx_cols].copy()
        num["arrival_delay_in_minutes"] = num["arrival_delay_in_minutes"].fillna(-1)
        num = num.fillna(-1).to_numpy(np.float32)
        num = (num - num.mean(0)) / (num.std(0) + 1e-6)
        cats = np.column_stack([pd.Categorical(df[c]).codes for c in cat_cols]).astype(np.float32)
        ctx = np.column_stack([num, cats]).astype(np.float32)
        return r, ctx

    R_tr, C_tr = build(tr)
    R_te, C_te = build(te)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] ratings={len(R)} ctx={C_tr.shape[1]} device={device}", flush=True)

    oof = np.zeros(len(tr))
    test_pred = np.zeros(len(te))
    fl = sorted(np.unique(folds))
    t0 = time.time()

    def batch_predict(model, r_np, c_np, bs=8192):
        """Batched inference: a full 300k-row forward pass in one call OOMs the
        cuDNN GRU workspace (tried to allocate 23 GiB)."""
        out = np.empty(len(r_np), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(r_np), bs):
                out[i:i + bs] = torch.sigmoid(model(
                    torch.from_numpy(r_np[i:i + bs]).to(device),
                    torch.from_numpy(c_np[i:i + bs]).to(device))).cpu().numpy()
        return out

    for k in fl:
        tri = np.where(folds != k)[0]
        vai = np.where(folds == k)[0]
        va_sum = np.zeros(len(vai))
        te_sum = np.zeros(len(te))
        for s in args.seeds:
            torch.manual_seed(s)
            model = SeqRatNet(ctx_dim=C_tr.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            lossf = nn.BCEWithLogitsLoss()
            r_t = torch.from_numpy(R_tr[tri]).to(device)
            c_t = torch.from_numpy(C_tr[tri]).to(device)
            y_t = torch.from_numpy(y[tri].astype(np.float32)).to(device)
            n = len(tri)
            model.train()
            for ep in range(args.epochs):
                perm = torch.randperm(n, device=device)
                for i in range(0, n, args.batch):
                    idx = perm[i:i + args.batch]
                    opt.zero_grad()
                    out = model(r_t[idx], c_t[idx])
                    loss = lossf(out, y_t[idx])
                    loss.backward()
                    opt.step()
            model.eval()
            va_sum += batch_predict(model, R_tr[vai], C_tr[vai])
            te_sum += batch_predict(model, R_te, C_te)
        oof[vai] = va_sum / len(args.seeds)
        test_pred += te_sum / (len(fl) * len(args.seeds))
        print(f"   fold {k}: {roc_auc_score(y[vai], oof[vai]):.6f}  ({time.time()-t0:.0f}s)", flush=True)

    auc = roc_auc_score(y, oof)
    print(f"[result] {args.name} OOF AUC = {auc:.6f}")
    pd.DataFrame({C.ID: tr[C.ID], C.TARGET: oof, C.FOLD: folds}).to_csv(
        C.OOF / f"{args.name}_oof.csv", index=False)
    pd.DataFrame({C.ID: te[C.ID], C.TARGET: test_pred}).to_csv(
        C.SUBMISSIONS / f"{args.name}.csv", index=False)
    (C.LOGS / f"{args.name}.json").write_text(json.dumps(
        dict(name=args.name, oof_auc=auc, seeds=args.seeds, epochs=args.epochs), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
