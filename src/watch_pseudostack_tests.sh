#!/usr/bin/env bash
# Wait for the stack-teacher pseudo RealMLP member, then run both stack tests:
#   (a) 114 + pseudoStack
#   (b) CH136 + pseudoStack   (CH136 = 114 + 22 public members from sachith7)
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10

while [ ! -f logs/realmlp_f10_pseudoStack.json ]; do sleep 60; done
echo "[watch2] pseudoStack member ready"

CH=$(ls sweep2/sachith7_x/*.npz | xargs -n1 basename | sed 's/\.npz//' | sed 's/^/ch_/' | tr '\n' ' ')

if [ ! -f logs/stacklr_candidate_PS115.json ]; then
  $PY src/stack_from_log.py --base logs/stacklr_candidate_TABPFN114.json \
    --add-ours realmlp_f10_pseudoStack --out candidate_PS115 --C 0.03 \
    > logs/candidate_PS115.out 2>&1
fi
echo "[watch2] PS115 done"

if [ ! -f logs/stacklr_candidate_CH137.json ]; then
  $PY src/stack_from_log.py --base logs/stacklr_candidate_TABPFN114.json \
    --add-pub $CH --add-ours realmlp_f10_pseudoStack --out candidate_CH137 --C 0.03 \
    > logs/candidate_CH137.out 2>&1
fi
echo "[watch2] CH137 done"

echo "===== PS115 verdict ====="
$PY src/compare_stacks.py logs/stacklr_anchor114.json logs/stacklr_candidate_PS115.json --label PS115 || true
echo "===== CH137 verdict ====="
$PY src/compare_stacks.py logs/stacklr_anchor114.json logs/stacklr_candidate_CH137.json --label CH137 || true
echo "[watch2] all done"
