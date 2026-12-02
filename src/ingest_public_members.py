#!/usr/bin/env python3
"""Ingest public OOF/test member files (npy pairs, npz, or csv) into shared/.

    python src/ingest_public_members.py --dir sweep3/xyz_x --prefix p3

Every accepted member is written as shared/oof_<prefix>_<name>.npy and
shared/test_<prefix>_<name>.npy (rows in train.csv / test.csv file order).
Reports AUC, correlation with the anchor stack, and skips bad/misaligned files.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import s6e10_common as C


def _clean(x: np.ndarray) -> np.ndarray | None:
    x = np.asarray(x, dtype=np.float64).ravel()
    if not np.isfinite(x).all():
        return None
    if x.min() < 0 or x.max() > 1:
        # allow logits by squashing
        x = 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
    return x


def discover(root: str):
    """Yield (name, oof_array, test_array) for the formats we have seen."""
    files = sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True))
    by_name = {}
    for f in files:
        base = os.path.basename(f)
        if f.endswith(".npz"):
            z = np.load(f)
            keys = {k.lower(): k for k in z.files}
            if "oof" in keys and "test" in keys:
                yield base[:-4], z[keys["oof"]], z[keys["test"]]
            continue
        if f.endswith(".npy"):
            if base.startswith("oof_"):
                partner = f.replace("oof_", "test_")
                if os.path.exists(partner):
                    yield base[4:-4], np.load(f), np.load(partner)
            continue
        if f.endswith(".csv"):
            low = base.lower()
            if "oof" in low:
                name = base.lower().replace("_oof", "").replace("oof_", "").replace(".csv", "")
                cands = [os.path.join(root, p) for p in os.listdir(root)
                         if p.endswith(".csv") and "oof" not in p.lower()]
                # pair with a submission/test csv when one exists
                for c in cands:
                    yield name, pd.read_csv(f), pd.read_csv(c)
                    break


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--corr-sub", type=int, default=150_000)
    args = ap.parse_args()

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    anchor = truth[[C.ID]].merge(
        pd.read_csv(C.OOF / "anchor114_member_oof.csv")[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
    rng = np.random.RandomState(0)
    idx = rng.choice(len(y), min(args.corr_sub, len(y)), replace=False)

    ok = skip = 0
    rows = []
    for name, oof, test in discover(args.dir):
        o = oof[C.TARGET].to_numpy() if isinstance(oof, pd.DataFrame) and C.TARGET in oof.columns else oof
        t = test[C.TARGET].to_numpy() if isinstance(test, pd.DataFrame) and C.TARGET in test.columns else test
        oc, tc = _clean(o), _clean(t)
        if oc is None or tc is None or len(oc) != len(y) or len(tc) != 299_844:
            print(f"[skip] {name}: bad shape/values (oof={len(np.ravel(oof))}, test={len(np.ravel(test))})")
            skip += 1
            continue
        key = f"{args.prefix}_{name}"
        np.save(C.ROOT / "shared" / f"oof_{key}.npy", oc.astype(np.float32))
        np.save(C.ROOT / "shared" / f"test_{key}.npy", tc.astype(np.float32))
        auc = roc_auc_score(y, oc)
        corr = spearmanr(oc[idx], anchor[idx]).statistic
        rows.append((key, auc, corr))
        ok += 1

    rows.sort(key=lambda r: -r[1])
    print(f"\n{'member':34s} {'OOF AUC':9s} {'corr(anchor)':12s}")
    for k, a, c in rows:
        print(f"{k:34s} {a:.6f} {c:12.5f}")
    print(f"\n[result] ingested {ok}, skipped {skip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
