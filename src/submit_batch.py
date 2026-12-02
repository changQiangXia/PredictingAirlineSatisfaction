#!/usr/bin/env python3
"""Submit a list of verified candidates and log the leaderboard read-out after each.

Only run this with the user's explicit go-ahead: every candidate burns one of the
daily submission slots.  For each name it

  1. prints the md5 and runs guard_submission.py (aborts on FAIL),
  2. uploads with kaggle_submit_fixhost.py (sibling-host workaround),
  3. waits for the score, then records the team rank / representative submission
     in logs/lb_watch.csv so the fine-grained tie order can be tracked.

    python src/submit_batch.py --names mix_cx12_sup08 mix_cx12_sup15 --dry-run
    python src/submit_batch.py --names mix_cx12_sup08            # real submission
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
KAGGLE = "/root/miniconda3/envs/kaggle/bin/kaggle"
SKILL = Path("/root/.codex/skills/nvidia-kaggle-skill/scripts")
COMP = "playground-series-s6e10"
TEAM_ID = 17024637


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **kw)


def guard(name: str) -> None:
    md5 = run(["md5sum", f"submissions/{name}.csv"]).stdout.split()[0]
    g = run([PY, "src/guard_submission.py", "--submission", f"submissions/{name}.csv",
             "--sample", "input/sample_submission.csv"])
    status = "PASS" if "PASS" in g.stdout else "FAIL"
    print(f"[guard] {name} md5={md5} -> {status}")
    if status != "PASS":
        raise SystemExit(f"guard failed for {name}")


def submit(name: str) -> int:
    r = run([PY, "src/kaggle_submit_fixhost.py", "--competition", COMP,
             "--file", f"submissions/{name}.csv", "--message", f"{name} (batch)"])
    print("      " + (r.stdout.strip().splitlines() or ["<no output>"])[-1])
    ref = 0
    if "ref" in r.stdout:
        ref = int(r.stdout.split('"ref": ')[1].split("}")[0])
    return ref


def score_of(ref: int, wait_s: int = 420) -> str:
    deadline = time.time() + wait_s
    while time.time() < deadline:
        out = run([KAGGLE, "competitions", "submissions", "-c", COMP]).stdout
        for line in out.splitlines():
            if line.strip().startswith(str(ref)):
                parts = line.split()
                sc = [p for p in parts if p.startswith("0.9")]
                if sc and "COMPLETE" in line:
                    return sc[-1]
        time.sleep(30)
    return "?"


def lb_readout() -> tuple[int, int, str]:
    """Return (rank, representative submissionId, displayed score) for our team."""
    code = (
        "import sys; sys.path.insert(0,'%s');\n"
        "from runtime import kaggle_web_service\n"
        "c=kaggle_web_service()\n"
        "b=c.post('competitions.LeaderboardService/GetLeaderboard', {'competitionId': 125224})\n"
        "for e in (b.get('publicLeaderboard') or []):\n"
        "    if e.get('teamId')==%d: print(e['rank'], e['submissionId'], e['displayScore'])\n"
    ) % (SKILL, TEAM_ID)
    out = run([PY, "-c", code], env={"KAGGLE_API_TOKEN": Path("/root/.kaggle/access_token").read_text().strip(),
                                     "PATH": "/usr/bin:/bin"}).stdout.strip().split()
    if len(out) == 3:
        return int(out[0]), int(out[1]), out[2]
    return -1, -1, "?"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for name in args.names:
        print(f"== {name}")
        guard(name)
        if args.dry_run:
            continue
        ref = submit(name)
        sc = score_of(ref)
        rank, rep, disp = lb_readout()
        line = f"{time.strftime('%Y-%m-%dT%H:%M', time.gmtime())},{rank},{rep},{disp},{name} ref={ref} score={sc}"
        with (ROOT / "logs" / "lb_watch.csv").open("a") as fh:
            fh.write(line + "\n")
        print(f"[lb] rank {rank} rep {rep} ({disp}) | {name} -> {sc} (ref {ref})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
