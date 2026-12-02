#!/usr/bin/env python3
"""DeepFM-style factorization machine for S6E10 (GPU).

Motivation: S6E5's diversity analysis found FFM/FM-family models to be the most
orthogonal contributors (Spearman ~0.85 vs the GBDT pool). Our pool only has
two public DeepFM members, so this trains our own on our strongest features.

    python src/fm_net.py --name fm_deep --seeds 42 7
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


class DeepFM(nn.Module):
    def __init__(self, card, n_num, emb=16, hidden=(128, 64), drop=0.2):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb) for c in card])
        self.linear = nn.ModuleList([nn.Embedding(c, 1) for c in card])
        self.num_in = nn.Linear(n_num, hidden[0])
        self.mlp = nn.Sequential(
            nn.SiLU(), nn.Dropout(drop), nn.Linear(hidden[0], hidden[1]), nn.SiLU(),
            nn.Dropout(drop), nn.Linear(hidden[1], 1),
        )
        self.bias = nn.Parameter(torch.zeros(1))
        self.emb = self.embs[0].embedding_dim if len(self.embs) else 0

    def forward(self, xc, xn):
        vecs = [e(xc[:, i]) for i, e in enumerate(self.embs)]
        first = sum(l(xc[:, i]).squeeze(1) for i, l in enumerate(self.linear))
        if vecs:
            V = torch.stack(vecs, dim=1)                    # B x F x emb
            fm = 0.5 * ((V.sum(1) ** 2).sum(1) - (V ** 2).sum(2).sum(1))
        else:
            fm = 0.0
        return first + fm + self.mlp(self.num_in(xn)).squeeze(1) + self.bias


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="fm_deep")
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 7])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--fold-file", default="train_folds.csv")
    args = ap.parse_args()

    tr, te = C.load_raw()
    y = tr[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / args.fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()

    cat_cols = [c for c in ["class", "type_of_travel", "customer_type", "gender"] if c in tr.columns]
    num_cols = [c for c in ["age", "flight_distance", "departure_delay_in_minutes",
                            "arrival_delay_in_minutes"] + C.RATINGS if c in tr.columns]
    # discretised copies of the high-cardinality numerics act as extra categoricals
    extra = []
    for base, bins in [("flight_distance", 60), ("age", 20)]:
        if base in tr.columns:
            name = f"{base}_bin"
            tr[name] = pd.qcut(tr[base], bins, duplicates="drop").cat.codes
            te[name] = pd.cut(te[base], pd.qcut(tr[base], bins, duplicates="drop").cat.categories).cat.codes
            extra.append(name)

    def build(df):
        xc = np.column_stack([pd.Categorical(df[c]).codes for c in cat_cols + extra]).astype(np.int64)
        xn = df[num_cols].copy()
        xn["arrival_delay_in_minutes"] = xn["arrival_delay_in_minutes"].fillna(-1)
        xn = xn.fillna(-1).to_numpy(np.float32)
        return xc, xn

    XC_tr, XN_tr = build(tr)
    XC_te, XN_te = build(te)
    mu, sd = XN_tr.mean(0), XN_tr.std(0) + 1e-6
    XN_tr = (XN_tr - mu) / sd
    XN_te = (XN_te - mu) / sd
    card = [int(max(XC_tr[:, i].max(), XC_te[:, i].max())) + 2 for i in range(XC_tr.shape[1])]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] cats={len(card)} nums={XN_tr.shape[1]} device={device}", flush=True)

    oof = np.zeros(len(tr))
    test_pred = np.zeros(len(te))
    fl = sorted(np.unique(folds))
    t0 = time.time()
    for k in fl:
        tri = np.where(folds != k)[0]
        vai = np.where(folds == k)[0]
        va_sum = np.zeros(len(vai)); te_sum = np.zeros(len(te))
        for s in args.seeds:
            torch.manual_seed(s)
            model = DeepFM(card, XN_tr.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            lossf = nn.BCEWithLogitsLoss()
            xc_t = torch.from_numpy(XC_tr[tri]).to(device)
            xn_t = torch.from_numpy(XN_tr[tri]).to(device)
            y_t = torch.from_numpy(y[tri].astype(np.float32)).to(device)
            n = len(tri)
            model.train()
            for ep in range(args.epochs):
                perm = torch.randperm(n, device=device)
                for i in range(0, n, args.batch):
                    idx = perm[i:i + args.batch]
                    opt.zero_grad()
                    loss = lossf(model(xc_t[idx], xn_t[idx]), y_t[idx])
                    loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                va_sum += torch.sigmoid(model(torch.from_numpy(XC_tr[vai]).to(device),
                                              torch.from_numpy(XN_tr[vai]).to(device))).cpu().numpy()
                te_sum += torch.sigmoid(model(torch.from_numpy(XC_te).to(device),
                                              torch.from_numpy(XN_te).to(device))).cpu().numpy()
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
