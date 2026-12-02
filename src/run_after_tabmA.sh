#!/usr/bin/env bash
# Wait for TabM chunk A, then: chunk B -> merge -> stack test (C1) -> MLP-PLR / TabR probes.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while [ ! -f logs/tabmA24.json ]; do sleep 60; done
echo "[chain2] chunk A done"

if [ ! -f logs/tabmB24.json ]; then
  $PY src/realmlp_full_fe.py --name tabmB24 --seeds 42 --n-epochs 24 --arch tabm \
    --fold-file train_folds10.csv --fold-list 5 6 7 8 9 --no-with-ours \
    --pseudo-prefix pseudo_fold > logs/tabmB24.out 2>&1
fi
echo "[chain2] chunk B done"

$PY src/merge_chunks.py --names tabmA24 tabmB24 --out tabm_f10_ps24 > logs/merge_tabm.out 2>&1
echo "[chain2] merge done"

$PY src/stack_from_log.py --base logs/stacklr_candidate_TABPFN114.json \
  --add-ours tabm_f10_ps24 --out candidate_TABM115 --C 0.03 \
  > logs/candidate_TABM115.out 2>&1
echo "[chain2] stack test done"

$PY src/realmlp_full_fe.py --name mlp_plr_probe --seeds 42 --max-folds 1 \
  --n-epochs 100 --arch mlp_plr --fold-file train_folds.csv --no-with-ours --inner-val 1 \
  > logs/mlp_plr_probe.out 2>&1
echo "[chain2] mlp_plr done"

$PY src/realmlp_full_fe.py --name tabr_probe --seeds 42 --max-folds 1 \
  --n-epochs 24 --arch tabr --fold-file train_folds.csv --no-with-ours --inner-val 1 \
  > logs/tabr_probe.out 2>&1
echo "[chain2] tabr done"
