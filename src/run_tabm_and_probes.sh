#!/usr/bin/env bash
# Rebuild the TabM member in two independent chunks (restart-safe), merge it,
# then continue the NN family probes on fold 0. Sequential: one GPU job at a time.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ ! -f logs/tabmA24.json ]; then
  $PY src/realmlp_full_fe.py --name tabmA24 --seeds 42 --n-epochs 24 --arch tabm \
    --fold-file train_folds10.csv --fold-list 0 1 2 3 4 --no-with-ours \
    --pseudo-prefix pseudo_fold > logs/tabmA24.out 2>&1
fi
echo "[chain] chunk A done"

if [ ! -f logs/tabmB24.json ]; then
  $PY src/realmlp_full_fe.py --name tabmB24 --seeds 42 --n-epochs 24 --arch tabm \
    --fold-file train_folds10.csv --fold-list 5 6 7 8 9 --no-with-ours \
    --pseudo-prefix pseudo_fold > logs/tabmB24.out 2>&1
fi
echo "[chain] chunk B done"

$PY src/merge_chunks.py --names tabmA24 tabmB24 --out tabm_f10_ps24 > logs/merge_tabm.out 2>&1
echo "[chain] tabm merged"

$PY src/realmlp_full_fe.py --name ftt_probe --seeds 42 --max-folds 1 \
  --n-epochs 80 --arch ftt --fold-file train_folds.csv --no-with-ours --inner-val 1 \
  > logs/ftt_probe.out 2>&1
echo "[chain] ftt done"

$PY src/realmlp_full_fe.py --name mlp_plr_probe --seeds 42 --max-folds 1 \
  --n-epochs 100 --arch mlp_plr --fold-file train_folds.csv --no-with-ours --inner-val 1 \
  > logs/mlp_plr_probe.out 2>&1
echo "[chain] mlp_plr done"

$PY src/realmlp_full_fe.py --name tabr_probe --seeds 42 --max-folds 1 \
  --n-epochs 24 --arch tabr --fold-file train_folds.csv --no-with-ours --inner-val 1 \
  > logs/tabr_probe.out 2>&1
echo "[chain] tabr done"
