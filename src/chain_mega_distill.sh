#!/usr/bin/env bash
# Incubate the next candidate: mega-stack teacher -> fold-safe pseudo labels ->
# RealMLP (aux_ev features) student -> stack test vs the mega stack.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while [ ! -f external/megaT_fold9.csv ]; do sleep 60; done
echo "[mega-distill] pseudo labels ready"

if [ ! -f logs/realmlp_f10_megaPS.json ]; then
  $PY src/realmlp_full_fe.py --name realmlp_f10_megaPS --seeds 42 7 202 --n-epochs 4 \
    --fold-file train_folds10.csv --with-ours --feat-table nn_features2 --auxev 1 \
    --pseudo-prefix megaT_fold > logs/realmlp_f10_megaPS.out 2>&1
fi
echo "[mega-distill] student trained"

# stack test: mega pool + the new student
$PY src/stack_all.py --out mega_student --C 0.03 --emit-extra --add-ours realmlp_f10_megaPS \
  > logs/mega_student.out 2>&1 || true
echo "[mega-distill] stack test attempted"

$PY src/compare_stacks.py logs/stacklr_mega_c0.03.json logs/stacklr_mega_student.json \
  --label "mega_student vs mega" || true
echo "[mega-distill] all done"
