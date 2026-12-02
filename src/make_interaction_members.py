#!/usr/bin/env python3
"""Build pairwise-interaction meta-features for the stacker.

A linear stacker on member logits is the optimal *linear* combiner; a cheap way
to test whether the meta-level needs curvature is to add products of the
strongest members' standardized logits as extra columns (a 2nd-order polynomial
meta-learner).

The stacker consumes probability-like vectors and logit-transforms them, so we
push each product through a sigmoid: sigmoid maps (-inf, inf) -> (0, 1) and the
loader's logit inverts it exactly (up to clipping), while the loader's
standardisation removes the scale factor.

    python src/make_interaction_members.py --base logs/stacklr_mega_clean331_c003.json --top 10
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--scale", type=float, default=2.0,
                    help="logit scale before the sigmoid (keeps values off 0/1)")
    args = ap.parse_args()

    log = json.loads((C.ROOT / args.base).read_text())
    w = pd.Series(log["weights"])
    top = w.reindex(w.abs().sort_values(ascending=False).index).index.tolist()[:args.top]
    truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID])
    te_ids = pd.read_csv(C.INPUT / "test.csv", usecols=[C.ID])[C.ID].to_numpy()

    oofs, tests = [], []
    for name in top:
        prov, m = name.split(":", 1)
        if prov == "ours":
            o = pd.read_csv(C.OOF / f"{m}_oof.csv")
            t = pd.read_csv(C.SUBMISSIONS / f"{m}.csv")
            oo = truth[[C.ID]].merge(o[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
            tt = t[C.TARGET].to_numpy()
        else:
            oo = np.load(C.ROOT / "shared" / f"oof_{m}.npy")
            tt = np.load(C.ROOT / "shared" / f"test_{m}.npy")
        oofs.append(oo); tests.append(tt)

    def std_logit(v):
        p = np.clip(np.asarray(v, np.float64), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        return (z - z.mean()) / (z.std() + 1e-9)

    Z = [std_logit(v) for v in oofs]
    Zt = [std_logit(v) for v in tests]
    made = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            for tag, A, B, ids in (("oof", Z[i], Z[j], None), ("test", Zt[i], Zt[j], None)):
                pass
            o = 1.0 / (1.0 + np.exp(-np.clip(Z[i] * Z[j] / args.scale, -30, 30)))
            t = 1.0 / (1.0 + np.exp(-np.clip(Zt[i] * Zt[j] / args.scale, -30, 30)))
            name = f"ix_{i}_{j}"
            np.save(C.ROOT / "shared" / f"oof_{name}.npy", o)
            np.save(C.ROOT / "shared" / f"test_{name}.npy", t)
            made.append(name)
    print(f"[ok] built {len(made)} interaction members from top-{len(top)}: "
          f"{[n.split(':',1)[1] for n in top][:5]} ...")
    (C.LOGS / "_interaction_names.txt").write_text(" ".join(made))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
