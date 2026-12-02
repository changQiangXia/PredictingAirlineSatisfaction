#!/usr/bin/env python3
"""Stack every available member (ours + all ingested public libraries).

    python src/stack_all.py --out mega_stack --C 0.003 [--exclude-prefix tfm_ ...]

Discovers:
  - ours: oof/<name>_oof.csv for names that also have submissions/<name>.csv
  - public: shared/oof_<name>.npy with a matching test_<name>.npy
Deduplicates by exact OOF bytes and by近乎完全相关 (>0.9999) members, then
delegates to stack_lr (same nested protocol used everywhere in this project).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.003)
    ap.add_argument("--exclude-prefix", nargs="*", default=[],
                    help="skip public members whose name starts with any of these")
    ap.add_argument("--include-prefix", nargs="*", default=None,
                    help="if set, only public members whose name starts with one of these")
    ap.add_argument("--exclude-ours", nargs="*", default=[],
                    help="drop our own members whose name contains any of these substrings")
    ap.add_argument("--corr-dedupe", type=float, default=0.99995)
    ap.add_argument("--sub", type=int, default=120_000, help="rows used for corr dedupe")
    ap.add_argument("--emit-fold-pseudo", default=None,
                    help="also write external/<prefix><k>.csv fold-safe pseudo labels")
    ap.add_argument("--pseudo-thr", type=float, default=0.97)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--emit-extra", nargs="*", default=[],
                    help="extra raw args passed to stack_lr")
    args = ap.parse_args()

    ours = []
    for f in sorted(os.listdir(C.OOF)):
        if not f.endswith("_oof.csv"):
            continue
        name = f[:-8]
        if name.endswith("_member") or name.startswith("candidate_") or name.startswith("tmp"):
            continue
        if not (C.SUBMISSIONS / f"{name}.csv").exists():
            continue
        if any(sub in name for sub in args.exclude_ours):
            continue
        # fold-chunked members cover only some folds: their OOF column is mostly
        # exact zeros while their test prediction is complete, which corrupts the
        # standardisation (train sd ~0 vs full-scale test column). Drop them.
        col = pd.read_csv(C.OOF / f, usecols=[C.TARGET])[C.TARGET].to_numpy()
        if (col == 0).mean() > 0.01:
            print(f"[skip] {name}: OOF column is {(col==0).mean():.0%} zeros (fold-chunked)")
            continue
        ours.append(name)

    pub = []
    for f in sorted(os.listdir(C.ROOT / "shared")):
        if not f.startswith("oof_") or not f.endswith(".npy"):
            continue
        name = f[4:-4]
        if not (C.ROOT / "shared" / f"test_{name}.npy").exists():
            continue
        if any(name.startswith(p) for p in args.exclude_prefix):
            continue
        if args.include_prefix and not any(name.startswith(p) for p in args.include_prefix):
            continue
        col = np.load(C.ROOT / "shared" / f"oof_{name}.npy")
        if (col == 0).mean() > 0.01:
            print(f"[skip] {name}: OOF column is {(col==0).mean():.0%} zeros")
            continue
        pub.append(name)

    # ---- dedupe by exact bytes ----
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
    y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()
    rng = np.random.RandomState(0)
    idx = rng.choice(len(y), min(args.sub, len(y)), replace=False)
    seen_hash, seen_vec, keep_pub = set(), [], []
    dropped = 0
    for name in pub:
        vec = np.load(C.ROOT / "shared" / f"oof_{name}.npy")
        h = hashlib.sha256(np.ascontiguousarray(vec).tobytes()).hexdigest()
        if h in seen_hash:
            dropped += 1
            continue
        seen_hash.add(h)
        v = vec[idx]
        dup = False
        for prev in seen_vec[-400:]:
            if spearmanr(v, prev).statistic > args.corr_dedupe:
                dup = True
                break
        if dup:
            dropped += 1
            continue
        seen_vec.append(v)
        keep_pub.append(name)
    print(f"[info] ours={len(ours)} public_kept={len(keep_pub)} public_dropped={dropped}")

    cmd = [sys.executable, str(C.ROOT / "src" / "stack_lr.py"),
           "--ours", *ours, "--public", *keep_pub,
           "--out", args.out, "--C", str(args.C), "--emit-member",
           "--fold-file", args.fold_file, *args.emit_extra]
    if args.emit_fold_pseudo:
        cmd += ["--emit-fold-pseudo", args.emit_fold_pseudo, "--pseudo-thr", str(args.pseudo_thr)]
    return subprocess.call(cmd, cwd=C.ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
