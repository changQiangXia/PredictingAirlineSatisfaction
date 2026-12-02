#!/usr/bin/env bash
# Approved final round:
#   1) wait for the te6/fast chain to finish
#   2) RealMLP with stack-teacher fold-safe pseudo labels (10 folds, thr 0.97)
#   3) TabPFN catfd10 with n_est=4 (probe fold0 with CPU-cache, then full member)
#   4) TabPFN catfd10 + original rows in context (ogctx, CPU-cache)
#   5) stack tests for every new member
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! grep -q "all done" logs/chain_tpf_round2.out 2>/dev/null; do sleep 60; done
echo "[final] round2 (te6/fast) done"

# ---- 2) RealMLP x stack-teacher pseudo ----
if [ ! -f logs/realmlp_f10_pseudoStack.json ]; then
  while [ ! -f external/stackteacher10_fold9.csv ]; do sleep 60; done
  $PY src/realmlp_full_fe.py --name realmlp_f10_pseudoStack --seeds 42 7 202 --n-epochs 4 \
    --fold-file train_folds10.csv --no-with-ours --pseudo-prefix stackteacher10_fold \
    > logs/realmlp_f10_pseudoStack.out 2>&1
fi
echo "[final] realmlp pseudoStack done"

# ---- 5) stack tests ----
for v in realmlp_f10_pseudoStack tpf5_catfd10_nest4 tpf5_catfd10_s1 tpf5_og tpf5_fast tpf5_te6; do
  if [ -f oof/${v}_oof.csv ] && [ ! -f logs/stacklr_candidate_TPF_${v}.json ]; then
    $PY src/stack_from_log.py --base logs/stacklr_candidate_TABPFN114.json --add-ours ${v} \
      --out candidate_TPF_${v} --C 0.03 > logs/candidate_TPF_${v}.out 2>&1
    echo "[final] stack test done for ${v}"
  fi
done
echo "[final] all done"
