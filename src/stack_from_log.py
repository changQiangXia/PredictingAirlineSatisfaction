#!/usr/bin/env python3
"""Re-run stack_lr starting from a saved member list, with optional additions."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="stacklr_*.json with a members list")
    ap.add_argument("--add-ours", nargs="*", default=[])
    ap.add_argument("--add-pub", nargs="*", default=[])
    ap.add_argument("--drop", nargs="*", default=[],
                    help="member names (without prefix) to remove before fitting")
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.03)
    ap.add_argument("--space", default="logit", choices=["logit", "rank"])
    ap.add_argument("--emit-fold-pseudo", default=None,
                    help="passthrough: write external/<prefix><k>.csv fold-safe stack pseudo-labels")
    ap.add_argument("--pseudo-thr", type=float, default=0.95)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--max-iter", type=int, default=None)
    ap.add_argument("--test-mean-folds", action="store_true")
    args = ap.parse_args()

    log = json.loads((C.ROOT / args.base).read_text())
    ours = [m.split(":", 1)[1] for m in log["members"] if m.startswith("ours:")]
    pub = [m.split(":", 1)[1] for m in log["members"] if m.startswith("pub:")]
    ours += [m for m in args.add_ours if m not in ours]
    pub += [m for m in args.add_pub if m not in pub]
    if args.drop:
        dropped = set(args.drop)
        ours = [m for m in ours if m not in dropped]
        pub = [m for m in pub if m not in dropped]
        print(f"[info] dropped: {sorted(dropped)}")

    cmd = [sys.executable, str(C.ROOT / "src" / "stack_lr.py"),
           "--ours", *ours, "--public", *pub, "--out", args.out, "--C", str(args.C),
           "--space", args.space]
    if args.emit_fold_pseudo:
        cmd += ["--emit-fold-pseudo", args.emit_fold_pseudo, "--pseudo-thr", str(args.pseudo_thr)]
        cmd += ["--fold-file", args.fold_file]
    if args.tol is not None:
        cmd += ["--tol", str(args.tol)]
    if args.max_iter is not None:
        cmd += ["--max-iter", str(args.max_iter)]
    if args.test_mean_folds:
        cmd += ["--test-mean-folds"]
    print(f"[info] {len(ours)} ours + {len(pub)} public = {len(ours) + len(pub)} members")
    return subprocess.call(cmd, cwd=C.ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
