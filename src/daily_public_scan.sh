#!/usr/bin/env bash
# Daily public-area scan for S6E10 (uses the NVIDIA kaggle skill indexes).
#   bash src/daily_public_scan.sh
# Prints: new kernels/discussions since the previous scan, our LB standing,
# and a short list of candidate files ready to submit.
set -u
SKILL=/root/.codex/skills/nvidia-kaggle-skill
PY=/root/miniconda3/envs/kaggle/bin/python
cd "$SKILL" || exit 1
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"

STAMP="/root/autodl-tmp/s6e10/logs/public_scan_stamp.txt"
LAST=$(cat "$STAMP" 2>/dev/null || echo "1970-01-01")
NOW=$(date -u +"%Y-%m-%d %H:%M")

echo "== S6E10 public scan $(date -u +'%Y-%m-%d %H:%M UTC') (last scan: $LAST)"
"$PY" ./scripts/kernel_ingest.py playground-series-s6e10 --max-pages 3 --sort-by dateCreated 2>&1 | tail -1
"$PY" ./scripts/discussion_ingest.py playground-series-s6e10 --max-pages 3 --sort-by created 2>&1 | tail -1

"$PY" - "$LAST" <<'PY'
import sqlite3, sys
last = sys.argv[1]
k = sqlite3.connect('data/kernels.db'); k.row_factory = sqlite3.Row
new_k = list(k.execute("SELECT kernel_ref,total_votes,last_run_time FROM kernels WHERE competition_id='playground-series-s6e10' AND last_run_time > ? ORDER BY total_votes DESC LIMIT 10", (last,)))
print(f"[kernels] {len(new_k)} updated since {last}")
for r in new_k:
    print(f"   {r['total_votes']:>3}  {r['kernel_ref'][:48]:<48} {r['last_run_time'][:16]}")
d = sqlite3.connect('data/discussions.db'); d.row_factory = sqlite3.Row
new_d = list(d.execute("SELECT discussion_id,title,votes,updated_at FROM discussions WHERE competition_id='playground-series-s6e10' AND updated_at > ? ORDER BY votes DESC LIMIT 10", (last,)))
print(f"[discussions] {len(new_d)} updated since {last}")
for r in new_d:
    print(f"   {r['votes']:>3}v #{r['discussion_id']} {(r['title'] or '')[:60]}")
PY

echo "$NOW" > "$STAMP"

cd /root/autodl-tmp/s6e10 || exit 1
echo "== our standing"
timeout 120 "$PY" -m kaggle competitions leaderboard -c playground-series-s6e10 --show 2>/dev/null | sed -n 3,9p
timeout 60 "$PY" -m kaggle competitions submission-limits -c playground-series-s6e10 2>/dev/null | head -3
echo "== ready candidates (see docs/CANDIDATES_2026_10_13.md)"
ls -1 submissions/mix_dual12b.csv submissions/hedge3.csv submissions/mix_ctx25.csv submissions/famBag6_mix25.csv 2>/dev/null
