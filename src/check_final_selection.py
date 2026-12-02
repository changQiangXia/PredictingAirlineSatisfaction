#!/usr/bin/env python3
"""Validate the persisted final two-seat selection (configs/final_selection.json).

Checks for every seat: file exists, md5 matches, guard passes, and reports the
rank correlation between the two seats (must be < 0.999 per the skill playbook).

    python src/check_final_selection.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    cfg = json.loads((ROOT / "configs" / "final_selection.json").read_text())
    ids = pd.read_csv(ROOT / "input" / "sample_submission.csv", usecols=["id"])["id"]
    scores = {}
    ok = True
    for seat, spec in cfg["seats"].items():
        path = ROOT / spec["path"]
        if not path.exists():
            print(f"[FAIL] {seat}: missing {path}")
            ok = False
            continue
        actual = md5(path)
        same = actual == spec["md5"]
        g = subprocess.run([sys.executable, "src/guard_submission.py", "--submission", str(path.relative_to(ROOT)),
                            "--sample", "input/sample_submission.csv"], cwd=ROOT, capture_output=True, text=True)
        guard_ok = "PASS" in g.stdout
        d = pd.read_csv(path)
        col = [c for c in d.columns if c != "id"][0]
        scores[seat] = d.set_index("id")[col].reindex(ids).to_numpy()
        print(f"[{seat}] {spec['file']} ref={spec['ref']} public={spec['public_score']} "
              f"md5={'OK' if same else 'MISMATCH'} guard={'PASS' if guard_ok else 'FAIL'}")
        ok = ok and same and guard_ok
    if len(scores) == 2:
        rho = float(spearmanr(scores["public"], scores["private"]).statistic)
        print(f"[pair] rho(public, private) = {rho:.6f} (target < 0.999)")
        ok = ok and rho < 0.999
    print("\n[result]", "ALL CHECKS PASS" if ok else "PROBLEMS FOUND")
    print(f"[manual] {cfg['manual_action_required']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
