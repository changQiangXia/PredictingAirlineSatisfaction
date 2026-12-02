#!/usr/bin/env bash
# Rebuild derived super-families + the bagged soup after new families land.
#   bash src/rebuild_soup.sh famBag4
set -u
cd /root/autodl-tmp/s6e10
PY=/root/miniconda3/envs/kaggle/bin/python
OUT="${1:-famBag4}"
export OMP_NUM_THREADS=8

echo "=== [1/4] derived super-families $(date +%H:%M:%S)"
"$PY" src/fam_derive.py --gate 0.96250 | tail -12

echo "=== [2/4] bagged soup -> $OUT $(date +%H:%M:%S)"
"$PY" src/fam_bag.py --out "$OUT" --rounds 16 --gate 0.96250

echo "=== [3/4] bridge doses vs the LB-verified anchor $(date +%H:%M:%S)"
for spec in "0.25 ${OUT}_mix25" "0.50 ${OUT}_mix50"; do
  set -- $spec
  "$PY" src/mix2.py --a "$OUT" --b d25_poolNN25 --wa "$1" --out "$2" | tail -2
done

echo "=== [4/4] guard + md5 $(date +%H:%M:%S)"
for f in "$OUT" "${OUT}_mix25" "${OUT}_mix50"; do
  "$PY" src/guard_submission.py --submission "submissions/$f.csv" --sample input/sample_submission.csv | tail -1
  md5sum "submissions/$f.csv"
done
echo "=== done $(date +%H:%M:%S)"
