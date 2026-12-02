#!/usr/bin/env python3
"""Append newly trained members to the member log used by the stack scripts.

    python src/extend_member_log.py --glob 'ptk_*' --out logs/stacklr_plus_ptk.json

The new members get weight 0.0 (weights are only used for ordering in the
top-K views); everything else is copied from the source log.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import s6e10_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="logs/stacklr_mega_clean331_c003.json")
    ap.add_argument("--glob", default="ptk_*")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    log = json.load(open(C.ROOT / args.src))
    members = list(log["members"])
    weights = dict(log["weights"])
    have = set(members)
    added = []
    for p in sorted(glob.glob(str(C.OOF / f"{args.glob}_oof.csv"))):
        n = os.path.basename(p).replace("_oof.csv", "")
        key = f"ours:{n}"
        if key in have or not (C.SUBMISSIONS / f"{n}.csv").exists():
            continue
        if not (C.LOGS / f"{n}.json").exists():
            print(f"[skip] {n}: no final log yet (run still in progress)")
            continue
        members.append(key)
        weights[key] = 0.0
        added.append(key)
    log["members"] = members
    log["weights"] = weights
    log["extended_with"] = added
    (C.ROOT / args.out).write_text(json.dumps(log, indent=2))
    print(f"[ok] {args.src} -> {args.out}: +{len(added)} members "
          f"({', '.join(a.split(':',1)[1] for a in added) or 'none'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
