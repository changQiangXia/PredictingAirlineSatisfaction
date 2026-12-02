#!/usr/bin/env bash
# Round 2 of full-context TabPFN variants: after the kitchen member exists, run
# the fold-safe TE variant and the 'fast' checkpoint variant, then stack-test all.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while [ ! -f oof/tpf5_kitchen_oof.csv ]; do sleep 60; done
echo "[round2] kitchen member found"

NAME=tpf5_te6 PARTS=catfd10,te6 bash src/run_tpf_variant_folds.sh
echo "[round2] te6 done"

NAME=tpf5_fast PARTS=catfd10 MODEL=fast bash src/run_tpf_variant_folds.sh
echo "[round2] fast done"

for v in tpf5_kitchen tpf5_te6 tpf5_fast; do
  if [ -f oof/${v}_oof.csv ] && [ ! -f logs/stacklr_candidate_TPF_${v}.json ]; then
    $PY src/stack_from_log.py --base logs/stacklr_candidate_TABPFN114.json --add-ours ${v} \
      --out candidate_TPF_${v} --C 0.03 > logs/candidate_TPF_${v}.out 2>&1
    echo "[round2] stack test done for ${v}"
  fi
done
echo "[round2] all done"
