#!/usr/bin/env python3
"""Sealed-fold adoption test for two stack candidates (S6E8-14th / S6E9-2nd protocol).

Reports the per-fold nested-AUC deltas (challenger - anchor), the fold-mean
delta with its standard error, and how many folds improved. Adoption rule we
use from now on: 5/5 folds positive AND fold_mean_delta >= 2 * SE.

    python src/compare_stacks.py logs/stacklr_candidate_TABPFN114.json logs/stacklr_candidate_RAW115.json
"""
from __future__ import annotations

import argparse
import json
import math

import s6e10_common as C


def load(path: str):
    d = json.loads((C.ROOT / path).read_text())
    folds = d.get("nested_folds")
    if folds is None:
        raise SystemExit(f"{path} has no nested_folds (re-run that stack with the patched stack_lr)")
    return d, folds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("anchor")
    ap.add_argument("challenger")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    a, fa = load(args.anchor)
    b, fb = load(args.challenger)
    if len(fa) != len(fb):
        raise SystemExit("fold counts differ; cannot compare")
    deltas = [x - y for x, y in zip(fb, fa)]
    mean = sum(deltas) / len(deltas)
    var = sum((d - mean) ** 2 for d in deltas) / (len(deltas) - 1) if len(deltas) > 1 else 0.0
    se = math.sqrt(var / len(deltas))
    pos = sum(1 for d in deltas if d > 0)
    print(f"anchor     {a['nested_auc']:.6f}  ({args.anchor})")
    print(f"challenger {b['nested_auc']:.6f}  ({args.challenger})")
    print(f"per-fold deltas: {[round(d, 6) for d in deltas]}")
    print(f"fold-mean delta = {mean:+.6f}  SE = {se:.6f}  ({mean/se if se else float('nan'):.2f} SE)")
    print(f"positive folds  = {pos}/{len(deltas)}")
    verdict = "ADOPT" if pos == len(deltas) and se > 0 and mean >= 2 * se else "REJECT"
    print(f"verdict ({args.label or '5/5 folds and >=2SE'}): {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
