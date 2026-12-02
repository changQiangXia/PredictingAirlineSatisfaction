#!/usr/bin/env python3
"""Build a label-free rank-bridge member from two existing OOF/test vectors.

Motivation (public intel, kozykappa 2026-10-08): najiama's Blend 04 and the
"04 -> 02 rank bridge" were among the strongest OOF/public signals in the
public stacking notebooks.  A rank bridge is not reproducible by a linear
combination of the two logits, so it is a genuinely new column for the LR
stack.

    bridge = pct_rank(A) + alpha * (pct_rank(B) - pct_rank(A))

Both rank transforms are row-wise and label-free, so the member is fold-safe.

Usage:
    python src/make_rank_bridge_member.py --a nj_nj04 --b nj_nj02 --alpha 0.165 \
        --name njrb0402_165
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]


def pct_rank(x: np.ndarray) -> np.ndarray:
    return rankdata(x, method="average") / len(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="shared member name for the anchor")
    ap.add_argument("--b", required=True, help="shared member name for the direction")
    ap.add_argument("--alpha", type=float, default=0.165)
    ap.add_argument("--name", required=True, help="new shared member name (no oof_/test_ prefix)")
    args = ap.parse_args()

    shared = ROOT / "shared"
    o_a = np.load(shared / f"oof_{args.a}.npy")
    t_a = np.load(shared / f"test_{args.a}.npy")
    o_b = np.load(shared / f"oof_{args.b}.npy")
    t_b = np.load(shared / f"test_{args.b}.npy")

    o = pct_rank(o_a) + args.alpha * (pct_rank(o_b) - pct_rank(o_a))
    t = pct_rank(t_a) + args.alpha * (pct_rank(t_b) - pct_rank(t_a))
    # keep the same value range as the source vectors (0..1 probabilities)
    o = np.clip(o, 1e-6, 1 - 1e-6)
    t = np.clip(t, 1e-6, 1 - 1e-6)

    np.save(shared / f"oof_{args.name}.npy", o)
    np.save(shared / f"test_{args.name}.npy", t)
    print(f"[ok] {args.name}: {args.a} -> {args.b} alpha={args.alpha} "
          f"oof={o.shape} test={t.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
