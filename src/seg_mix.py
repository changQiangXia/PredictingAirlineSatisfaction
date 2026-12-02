#!/usr/bin/env python3
"""Segment-conditioned refinement of the family soup.

Public "frontier autopsy" Strategy 1: personal-travel rows are where top models
disagree most, so fit dedicated per-segment weights and inject them inside each
segment only:
    final = anchor_rank(global)  +  lam * z_spec(within segment)
The anchor keeps the cross-segment calibration (73% vs 10% base rates), the
specialist only re-orders rows *inside* a segment.

Honest evaluation: segment weights and lambda are fitted on the four other folds
only, then applied to the held-out fold (same discipline as `fam_bag.py`).

    python src/seg_mix.py --anchor famBag --pool logs/famBag2.json --out segmix1
"""
from __future__ import annotations

import argparse
import glob
import os
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def r01(v: np.ndarray) -> np.ndarray:
    return rankdata(v) / len(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", default="famBag")
    ap.add_argument("--pool", default="logs/famBag2.json")
    ap.add_argument("--out", default="segmix1")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--lams", default="0,0.03,0.06,0.10,0.15,0.22,0.30,0.45")
    ap.add_argument("--lams2", default=None,
                    help="optional second lambda grid; the union of both is searched")
    ap.add_argument("--segment-col", default="Type of Travel")
    ap.add_argument("--segment-value", default="Personal Travel")
    ap.add_argument("--seg-cols", default=None,
                    help="comma-separated columns to define the segments (overrides --segment-col)")
    ap.add_argument("--gate", type=float, default=0.96250,
                    help="with --pool all: keep poolNN families whose own OOF AUC passes this gate")
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    seg_cols = args.seg_cols.split(",") if args.seg_cols else None
    if seg_cols is None:
        tr_s = pd.read_csv(C.INPUT / "train.csv", usecols=[args.segment_col])[args.segment_col].astype(str)
        te_s = pd.read_csv(C.INPUT / "test.csv", usecols=[args.segment_col])[args.segment_col].astype(str)
        tr_s = tr_s.eq(args.segment_value).astype(int)
        te_s = te_s.eq(args.segment_value).astype(int)
        seg_labels = ("other", args.segment_value)
    else:
        tr_s = (pd.read_csv(C.INPUT / "train.csv", usecols=seg_cols).astype(str)
                .agg("|".join, axis=1))
        te_s = (pd.read_csv(C.INPUT / "test.csv", usecols=seg_cols).astype(str)
                .agg("|".join, axis=1))
        both = pd.concat([tr_s, te_s], ignore_index=True)
        codes, uniques = pd.factorize(both)
        tr_s, te_s = codes[:len(tr_s)], codes[len(tr_s):]
        seg_labels = tuple(uniques)
    seg_tr, seg_te = np.asarray(tr_s), np.asarray(te_s)
    seg_ids = sorted(set(seg_tr.tolist()))
    print(f"[info] segments {seg_labels}: train shares "
          f"{[round(float((seg_tr == s).mean()), 3) for s in seg_ids]}", flush=True)

    if args.pool == "all":
        fams = []
        for p in sorted(glob.glob(str(C.OOF / "poolNN*_oof.csv"))):
            n = os.path.basename(p).replace("_oof.csv", "")
            if not (C.SUBMISSIONS / f"{n}.csv").exists() or "boost" in n.lower():
                continue
            d = pd.read_csv(C.OOF / f"{n}_oof.csv")
            v = np.nan_to_num(truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")
                              ["satisfaction"].to_numpy(), nan=0.5)
            own = float(np.mean([roc_auc_score(y[folds == k], v[folds == k]) for k in range(5)]))
            if own >= args.gate:
                fams.append(n)
        print(f"[info] --pool all: {len(fams)} families pass the {args.gate} gate", flush=True)
    else:
        spec = json.load(open(C.ROOT / args.pool))
        fams = spec.get("selected") or [f for bag in spec["bags"] for f in bag]
        fams = list(dict.fromkeys(fams))
    print(f"[info] component pool: {len(fams)} families", flush=True)

    def fn(v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v, dtype=float)
        for k in np.unique(folds):
            m = folds == k
            out[m] = r01(v[m])
        return out

    def loof(n: str) -> np.ndarray:
        d = pd.read_csv(C.OOF / f"{n}_oof.csv")
        return truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()

    def tst(n: str) -> np.ndarray:
        sub = pd.read_csv(C.SUBMISSIONS / f"{n}.csv")
        if "id" in sub.columns:
            sub = pd.DataFrame({"id": test_ids}).merge(sub[["id", "satisfaction"]], on="id", how="left")
        return r01(sub["satisfaction"].to_numpy())

    M = {n: fn(np.nan_to_num(loof(n), nan=0.5)) for n in fams}
    T = {n: tst(n) for n in fams}
    a_oof = fn(np.nan_to_num(loof(args.anchor), nan=0.5))
    a_tst = tst(args.anchor)
    base_oof = float(roc_auc_score(y, a_oof))
    print(f"[info] anchor {args.anchor}: OOF {base_oof:.7f}", flush=True)

    def seg_auc(score: np.ndarray, rows: np.ndarray, s: int) -> float:
        m = rows & (seg_tr == s)
        return float(roc_auc_score(y[m], score[m]))

    def greedy(rows: np.ndarray, s: int) -> list[str]:
        wins = sorted(fams, key=lambda n: -seg_auc(M[n], rows, s))
        sel = [wins[0]]
        best = seg_auc(M[sel[0]], rows, s)
        improved = True
        while improved and len(sel) < args.rounds:
            improved, pick = False, None
            for n in wins:
                if n in sel:
                    continue
                sc = seg_auc(sum(M[x] for x in sel + [n]) / (len(sel) + 1), rows, s)
                if sc > best + 1e-8:
                    best, pick = sc, n
            if pick:
                sel.append(pick)
                improved = True
        return sel

    lams = [float(x) for x in args.lams.split(",")]
    if args.lams2:
        lams = sorted(set(lams + [float(x) for x in args.lams2.split(",")]))
    oof_final = np.zeros(len(y))
    per_fold, seg_picks = [], []
    for k in range(5):
        trf, vaf = folds != k, folds == k
        z_tr_all, za_tr, za_va = np.zeros(len(y)), np.zeros(len(y)), np.zeros(int(vaf.sum()))
        z_va = np.zeros(int(vaf.sum()))
        mu_a_arr, sd_a_arr = np.zeros(len(y)), np.ones(len(y))
        mu_av, sd_av = np.zeros(int(vaf.sum())), np.ones(int(vaf.sum()))
        picks_k = {}
        for s in seg_ids:
            sel = greedy(trf, s)
            picks_k[s] = sel
            m_tr, m_va = trf & (seg_tr == s), vaf & (seg_tr == s)
            s_tr = sum(M[x] for x in sel)[m_tr] / len(sel)
            mu, sd = float(s_tr.mean()), float(s_tr.std() + 1e-9)
            z_tr_all[m_tr] = (s_tr - mu) / sd
            z_va[m_va[vaf]] = (sum(M[x] for x in sel)[m_va] / len(sel) - mu) / sd
            # the anchor's own within-segment z (same mu/sd convention)
            a_tr, a_va = a_oof[m_tr], a_oof[m_va]
            mu_a, sd_a = float(a_tr.mean()), float(a_tr.std() + 1e-9)
            za_tr[m_tr] = (a_tr - mu_a) / sd_a
            za_va[m_va[vaf]] = (a_va - mu_a) / sd_a
            mu_a_arr[m_tr], sd_a_arr[m_tr] = mu_a, sd_a
            mu_av[m_va[vaf]], sd_av[m_va[vaf]] = float(a_va.mean()), float(a_va.std() + 1e-9)
            print(f"   fold {k} seg {s}: {len(sel)} fams, within-seg AUC "
                  f"spec {seg_auc(sum(M[x] for x in sel)/len(sel), trf, s):.7f} vs "
                  f"anchor {seg_auc(a_oof, trf, s):.7f}",
                  flush=True)
        seg_picks.append(picks_k)
        best_lam, best_sc = 0.0, -1.0
        for lam in lams:
            mix_tr = (1 - lam) * za_tr[trf] + lam * z_tr_all[trf]
            sc = roc_auc_score(y[trf], mu_a_arr[trf] + sd_a_arr[trf] * mix_tr)
            if sc > best_sc:
                best_sc, best_lam = sc, lam
        oof_final[vaf] = mu_av + sd_av * ((1 - best_lam) * za_va + best_lam * z_va)
        per_fold.append((best_lam, float(roc_auc_score(y[vaf], oof_final[vaf]))))
        print(f"   fold {k}: lam={best_lam:.2f} honest held-out AUC {per_fold[-1][1]:.7f}", flush=True)

    auc = float(np.mean([roc_auc_score(y[folds == k], oof_final[folds == k]) for k in range(5)]))
    print(f"[result] {args.out}: OOF {auc:.7f} (anchor {base_oof:.7f}, delta {auc - base_oof:+.7f})")
    for s in seg_ids:
        lab = str(seg_labels[s]) if s < len(seg_labels) else str(s)
        m = seg_tr == s
        print(f"   segment {lab}: anchor {roc_auc_score(y[m], a_oof[m]):.7f} -> final "
              f"{roc_auc_score(y[m], oof_final[m]):.7f}")

    allf = np.ones(len(y), dtype=bool)
    z_test, fin = np.zeros(len(test_ids)), []
    z_full, za_full = np.zeros(len(y)), np.zeros(len(y))
    mu_a_full, sd_a_full = np.zeros(len(y)), np.ones(len(y))
    mu_t, sd_t = np.zeros(len(test_ids)), np.ones(len(test_ids))
    for s in seg_ids:
        sel = greedy(allf, s)
        fin.append(sel)
        m_tr = seg_tr == s
        s_tr = sum(M[x] for x in sel)[m_tr] / len(sel)
        mu, sd = float(s_tr.mean()), float(s_tr.std() + 1e-9)
        z_full[m_tr] = (s_tr - mu) / sd
        a_tr = a_oof[m_tr]
        mu_a_full[m_tr], sd_a_full[m_tr] = float(a_tr.mean()), float(a_tr.std() + 1e-9)
        za_full[m_tr] = (a_tr - mu_a_full[m_tr]) / sd_a_full[m_tr]
        m_te = np.where(seg_te == s)[0]
        s_te = sum(T[x] for x in sel) / len(sel)
        mu_te, sd_te = float(s_te[m_te].mean()), float(s_te[m_te].std() + 1e-9)
        z_test[m_te] = (s_te[m_te] - mu_te) / sd_te
        mu_t[m_te], sd_t[m_te] = float(a_tst[m_te].mean()), float(a_tst[m_te].std() + 1e-9)
        print(f"[info] final seg {s}: {sel}", flush=True)
    za_test = np.zeros(len(test_ids))
    for s in seg_ids:
        m_te = np.where(seg_te == s)[0]
        za_test[m_te] = (a_tst[m_te] - a_tst[m_te].mean()) / (a_tst[m_te].std() + 1e-9)
    best_lam, best_sc = 0.0, -1.0
    for lam in lams:
        sc = roc_auc_score(y, mu_a_full + sd_a_full * ((1 - lam) * za_full + lam * z_full))
        if sc > best_sc:
            best_sc, best_lam = sc, lam
    final_test = mu_t + sd_t * ((1 - best_lam) * za_test + best_lam * z_test)
    pd.DataFrame({"id": test_ids, "satisfaction": r01(final_test)}).to_csv(
        C.SUBMISSIONS / f"{args.out}.csv", index=False)
    (C.LOGS / f"{args.out}.json").write_text(json.dumps(dict(
        name=args.out, anchor=args.anchor, oof=auc, lam=best_lam,
        per_fold=[float(p[1]) for p in per_fold],
        picks=[{str(k): v for k, v in p.items()} for p in seg_picks],
        final_picks={str(i): v for i, v in enumerate(fin)}), indent=2))
    print(f"[saved] submissions/{args.out}.csv (lam={best_lam:.2f}, full-train OOF {best_sc:.7f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
