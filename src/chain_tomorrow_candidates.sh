#!/usr/bin/env bash
# Prepare (not submit) tomorrow's candidate set in the winning family:
#   sklearn (loosely-converged) LR on the 326-member pool that includes the
#   3rd distillation student, at C=0.03 and C=0.05.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10

while [ ! -f logs/realmlp_f10_megaPS_full.json ]; do sleep 60; done
echo "[tomorrow] 5th student ready"

BASE=logs/stacklr_mega_students_c003.json   # 325 members (megaT + 2 students)
for C in 0.03 0.05 0.015; do
  NAME=$(echo $C | tr -d '.')
  OUT=cand326_c${NAME}
  if [ ! -f logs/stacklr_${OUT}.json ]; then
    $PY src/stack_from_log.py --base $BASE --add-ours realmlp_f10_megaPS_full \
      --out $OUT --C $C > logs/${OUT}.out 2>&1
  fi
  echo "[tomorrow] $OUT done"
done

echo "[tomorrow] all candidates prepared"
