#!/usr/bin/env bash
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
while [ ! -f logs/cat_v4_pseudoStack.json ]; do sleep 60; done
echo "[cat] member ready"
$PY src/stack_from_log.py --base logs/stacklr_candidate_CH137.json \
  --add-ours cat_v4_pseudoStack --out candidate_CATPS138 --C 0.03 \
  > logs/candidate_CATPS138.out 2>&1
$PY src/compare_stacks.py logs/stacklr_candidate_CH137.json logs/stacklr_candidate_CATPS138.json \
  --label "CATPS138 vs CH137" || true
echo "[cat] all done"
