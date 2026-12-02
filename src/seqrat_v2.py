#!/usr/bin/env python3
"""Sequence-view GRU over the 13 service ratings, with the strong feature block
as context (aux expected-rating values + original-data teacher logits).

Why: S6E5's diversity analysis found sequence/FFM family members to be the most
orthogonal additions, but a ratings-only GRU is weak (~0.95 AUC) and gets little
stack weight. Feeding the aux-expected-value block + the original-data teacher
logits into the context keeps the architecture new while giving it real signal.

    python src/seqrat_v2.py --name seqrat_v2 --seeds 42 7 123 --epochs 3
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

FEAT_TRAIN = "nn_features2_train.parquet"
FEAT_TEST = "nn_features2_test.parquet"
CTX_EXTRA_PREFIX = ("auxev_",)
CTX_EXTRA_EXACT = ("orig_logit", "origb_logit")


class SeqRatV2(nn.Module):
    def __init__(self, n_ratings=13, emb=8, hidden=64, ctx_dim=27, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(6, emb)
        self.gru = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, 64), nn.SiLU(), nn.Dropout(drop))
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + 64, 96), nn.SiLU(), nn.Dropout(drop), nn.Linear(96, 1)
        )

    def forward(self, r, ctx):
        e = self.emb(r)
        h, _ = self.gru(e)
        h = h.max(dim=1).values
        return self.head(torch.cat([h, self.ctx(ctx)], dim=1)).squeeze(1)


def extra_ctx() -> tuple[np.ndarray, np.ndarray]:
    out = []
    for f in (FEAT_TRAIN, FEAT_TEST):
        d = pd.read_parquet(C.ROOT / f)
        cols = [c for c in d.columns if c.startswith(CTX_EXTRA_PREFIX)] + list(CTX_EXTRA_EXACT)
        M = d[cols].to_numpy(np.float64)
        M = np.clip(np.nan_to_num(M, nan=0.0), -30, 30)
        out.append(M.astype(np.float32))
    return out[0], out[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="seqrat_v2")
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 7, 123])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--fold-file", default="train_folds.csv")
    args = ap.parse_args()

    tr, te = C.load_raw()
    y = tr[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    R = [c for c in C.RATINGS if c in tr.columns]
    num_cols = [c for c in ["age", "flight_distance", "departure_delay_in_minutes",
                            "arrival_delay_in_minutes"] if c in tr.columns]
    cat_cols = [c for c in ["class", "type_of_travel", "customer_type", "gender"] if c in tr.columns]
    XE_tr, XE_te = extra_ctx()
    assert len(XE_tr) == len(tr) and len(XE_te) == len(te)

    def build(df, xe):
        r = df[R].fillna(0).clip(0, 5).to_numpy(np.int64)
        num = df[num_cols].copy()
        num["arrival_delay_in_minutes"] = num["arrival_delay_in_minutes"].fillna(-1)
        num = num.fillna(-1).to_numpy(np.float32)
        num = (num - num.mean(0)) / (num.std(0) + 1e-6)
        cats = np.column_stack([pd.Categorical(df[c]).codes for c in cat_cols]).astype(np.float32)
        return r, np.hstack([num, cats, xe]).astype(np.float32)

    R_tr, C_tr = build(tr, XE_tr)
    R_te, C_te = build(te, XE_te)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] ratings={len(R)} ctx={C_tr.shape[1]} device={device}", flush=True)

    oof = np.zeros(len(tr))
    test_pred = np.zeros(len(te))
    fl = sorted(np.unique(folds))
    t0 = time.time()

    def batch_predict(model, r_np, c_np, bs=8192):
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
            model = SeqRatV2(ctx_dim=C_tr.shape[1]).to(device)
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
                    loss = lossf(model(r_t[idx], c_t[idx]), y_t[idx])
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
