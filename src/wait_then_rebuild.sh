#!/usr/bin/env bash
# Wait until every family-generation driver has finished, then rebuild the soup.
#   setsid nohup bash src/wait_then_rebuild.sh famBag4 < /dev/null > logs/wait_rebuild.log 2>&1 &
set -u
cd /root/autodl-tmp/s6e10
OUT="${1:-famBag4}"
while pgrep -f "src/pool_nn_stack[.]py" > /dev/null \
   || pgrep -f "wave_pool_1011[.]sh" > /dev/null \
   || pgrep -f "_seed_driver[.]sh" > /dev/null \
   || pgrep -f "_ctx_driver[.]sh" > /dev/null; do
  sleep 60
done
echo "[wait] queue empty at $(date +%H:%M:%S) -> rebuilding $OUT"
bash src/rebuild_soup.sh "$OUT"
