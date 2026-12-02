#!/usr/bin/env bash
# Wait for the running TabM full member, then probe three further model families
# on fold 0 (single seed) to see if any of them lands in the "strong x new"
# quadrant. Each probe uses an internal validation split, so the scored fold is
# never used for early stopping.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10

while [ ! -f logs/tabm_f10_ps24.json ]; do sleep 60; done
echo "[chain] tabm finished, starting probes"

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
