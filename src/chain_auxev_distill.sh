#!/usr/bin/env bash
# Combined direction: RealMLP with Demidov FE + public aux_ev features + stack pseudo rows.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while [ ! -f logs/realmlp_f10_pseudoStack2.json ]; do sleep 60; done
echo "[auxev] pseudoStack2 done, starting auxev RealMLP"

if [ ! -f logs/realmlp_f10_auxev_ps.json ]; then
  $PY src/realmlp_full_fe.py --name realmlp_f10_auxev_ps --seeds 42 7 202 --n-epochs 4 \
    --fold-file train_folds10.csv --with-ours --feat-table nn_features2 --auxev 1 \
    --pseudo-prefix stackteacher10_fold > logs/realmlp_f10_auxev_ps.out 2>&1
fi
echo "[auxev] member trained"

$PY src/stack_from_log.py --base logs/stacklr_candidate_CH137.json \
  --add-ours realmlp_f10_auxev_ps --out candidate_AUXPS138 --C 0.03 \
  > logs/candidate_AUXPS138.out 2>&1
echo "[auxev] stack test done"

$PY src/compare_stacks.py logs/stacklr_candidate_CH137.json logs/stacklr_candidate_AUXPS138.json \
  --label "AUXPS138 vs CH137" || true
echo "[auxev] all done"
