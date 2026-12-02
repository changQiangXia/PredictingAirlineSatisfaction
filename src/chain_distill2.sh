#!/usr/bin/env bash
# Second round of the proven distillation direction:
#   1) wait for the CH136-teacher pseudo labels (stackCH_fold0..9)
#   2) train a second stack-teacher pseudo RealMLP (pseudoStack2)
#   3) test it in the stack (CH137 + pseudoStack2)
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while [ ! -f external/stackCH_fold9.csv ]; do sleep 60; done
echo "[distill2] CH136 pseudo labels ready"

if [ ! -f logs/realmlp_f10_pseudoStack2.json ]; then
  $PY src/realmlp_full_fe.py --name realmlp_f10_pseudoStack2 --seeds 42 7 202 --n-epochs 4 \
    --fold-file train_folds10.csv --no-with-ours --pseudo-prefix stackCH_fold \
    > logs/realmlp_f10_pseudoStack2.out 2>&1
fi
echo "[distill2] pseudoStack2 trained"

$PY src/stack_from_log.py --base logs/stacklr_candidate_CH137.json \
  --add-ours realmlp_f10_pseudoStack2 --out candidate_CH138 --C 0.03 \
  > logs/candidate_CH138.out 2>&1
echo "[distill2] CH138 tested"

$PY src/compare_stacks.py logs/stacklr_candidate_CH136.json logs/stacklr_candidate_CH138.json \
  --label "CH138 vs CH136" || true
$PY src/compare_stacks.py logs/stacklr_candidate_CH137.json logs/stacklr_candidate_CH138.json \
  --label "CH138 vs CH137" || true
echo "[distill2] all done"
