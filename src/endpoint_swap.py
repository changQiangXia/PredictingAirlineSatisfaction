#!/usr/bin/env python3
"""Turn a new (LB-transferable) endpoint into a family of ready-to-submit candidates.

Method that produced the only LB gain of the session (v2_gandalf2_d25 -> 0.96188):
take the two best LB-verified anchors (`blend_v2` 0.96187 and the new endpoint) and
mix them at a small dose, plus the "recipe-preserving" variant that injects the
endpoint into `blend_final` at the 10% dose that is already LB-proven.

    python src/endpoint_swap.py --endpoint metagandalf31_fnorm --tag fnorm

Writes submissions/{v2_<tag>_d10,d20,d25,d30,<tag>swap10,<tag>swap20}.csv and prints
the OOF fold-mean / delta vs blend_v2 (OOF ordering on this axis is known to be
unreliable -- it is reported for the record only; dose is chosen from the LB fit).
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import s6e10_common as C
from meta_mix import r01, core_oof, core_test


def test_ranks(name: str, test_ids) -> np.ndarray:
    d = pd.read_csv(C.SUBMISSIONS / f"{name}.csv")
    if "id" in d.columns:
        v = pd.DataFrame({"id": test_ids}).merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
    else:
        v = d["satisfaction"].to_numpy()
    return r01(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True, help="member name with oof/<name>_oof.csv + submissions/<name>.csv")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--anchor", default="blend_v2", help="LB-verified anchor to mix into")
    args = ap.parse_args()
    tag = args.tag or args.endpoint

    truth = pd.read_csv(C.INPUT / "train.csv", usecols=["id", "satisfaction"])
    y = truth["satisfaction"].astype(str).str.lower().eq("true").astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / "train_folds.csv", usecols=["fold"])["fold"].to_numpy()
    test_ids = pd.read_csv(C.INPUT / "test.csv", usecols=["id"])["id"].to_numpy()

    d = pd.read_csv(C.OOF / f"{args.endpoint}_oof.csv")
    eo = truth[["id"]].merge(d[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy()
    et = test_ranks(args.endpoint, test_ids)
    at = test_ranks(args.anchor, test_ids)

    def foldnorm(v):
        out = np.empty_like(v, dtype=float)
        for k in np.unique(folds):
            m = folds == k
            out[m] = r01(v[m])
        return out

    eo = foldnorm(eo)
    # anchor OOF: reconstructed blend_v2 = 0.9*blend_final + 0.1*pool tree meta
    from meta_mix import get_component
    _, _ = get_component("core", truth, test_ids)  # warm import path
    cf = core_oof(truth)
    lgbm = pd.read_csv(C.OOF / "stack_lgbm_member_member_oof.csv")
    lo = foldnorm(truth[["id"]].merge(lgbm[["id", "satisfaction"]], on="id", how="left")["satisfaction"].to_numpy())
    ao = foldnorm(r01(0.9 * r01(cf) + 0.1 * lo))
    cfo = foldnorm(cf); cft = core_test(test_ids)

    base = [roc_auc_score(y[folds == k], ao[folds == k]) for k in range(5)]
    print(f"anchor {args.anchor}: fold-mean {np.mean(base):.7f}")

    def build(prefix, w_anchor, w_end):
        to = r01(w_anchor * at + w_end * et)
        oo = r01(w_anchor * ao + w_end * eo)
        per = [roc_auc_score(y[folds == k], oo[folds == k]) for k in range(5)]
        dd = np.array(per) - np.array(base)
        pd.DataFrame({"id": test_ids, "satisfaction": to}).to_csv(C.SUBMISSIONS / f"{prefix}.csv", index=False)
        pd.DataFrame({"id": truth["id"], "satisfaction": oo, "fold": folds}).to_csv(C.OOF / f"{prefix}_oof.csv", index=False)
        print(f"{prefix:32s} OOF fold-mean {np.mean(per):.7f}  ΔvsAnchor {dd.mean():+.2e}  folds+ {int((dd>0).sum())}/5")
        return prefix

    made = []
    for dose in (0.10, 0.20, 0.25, 0.30):
        made.append(build(f"v2_{tag}_d{int(dose*100):02d}", 1 - dose, dose))
    # recipe-preserving: blend_final + 10% / 20% endpoint
    for dose in (0.10, 0.20):
        to = r01((1 - dose) * cft + dose * et)
        oo = r01((1 - dose) * cfo + dose * eo)
        per = [roc_auc_score(y[folds == k], oo[folds == k]) for k in range(5)]
        cf_base = [roc_auc_score(y[folds == k], cfo[folds == k]) for k in range(5)]
        dd = np.array(per) - np.array(cf_base)
        name = f"{tag}swap{int(dose*100)}"
        pd.DataFrame({"id": test_ids, "satisfaction": to}).to_csv(C.SUBMISSIONS / f"{name}.csv", index=False)
        print(f"{name:32s} OOF fold-mean {np.mean(per):.7f}  ΔvsBlendFinal {dd.mean():+.2e}  folds+ {int((dd>0).sum())}/5")
        made.append(name)

    print("[guard]")
    for n in made:
        r = subprocess.run([sys.executable, str(C.ROOT / "src/guard_submission.py"),
                            "--submission", str(C.SUBMISSIONS / f"{n}.csv"),
                            "--sample", str(C.INPUT / "sample_submission.csv")],
                           capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith("[result]")]
        print(f"  {n:32s} {line[0] if line else 'NO RESULT'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
