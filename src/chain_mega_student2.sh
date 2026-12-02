#!/usr/bin/env bash
# Second distillation student with a different feature space (all our features
# instead of aux_ev only), same mega-stack teacher. Gives the stack another
# decorrelated high-weight member.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while [ ! -f logs/realmlp_f10_megaPS.json ]; do sleep 60; done
echo "[student2] first student done"

if [ ! -f logs/realmlp_f10_megaPS_full.json ]; then
  $PY src/realmlp_full_fe.py --name realmlp_f10_megaPS_full --seeds 42 7 202 --n-epochs 4 \
    --fold-file train_folds10.csv --with-ours --feat-table nn_features2 \
    --pseudo-prefix megaT_fold > logs/realmlp_f10_megaPS_full.out 2>&1
fi
echo "[student2] second student trained"

$PY src/stack_all.py --out mega_students --C 0.03 \
  --emit-extra --add-ours realmlp_f10_megaPS realmlp_f10_megaPS_full \
  > logs/mega_students.out 2>&1 || true

$PY src/compare_stacks.py logs/stacklr_mega_c0.03.json logs/stacklr_mega_students.json \
  --label "mega+2students vs mega" || true
echo "[student2] all done"
