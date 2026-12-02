#!/usr/bin/env bash
# After each full-context TabPFN variant finishes, run the honest nested stack test.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
for v in tpf5_catfd10 tpf5_kitchen; do
  while [ ! -f oof/${v}_oof.csv ]; do sleep 120; done
  if [ ! -f logs/stacklr_candidate_TPF_${v}.json ]; then
    $PY src/stack_from_log.py --base logs/stacklr_candidate_TABPFN114.json --add-ours ${v} \
      --out candidate_TPF_${v} --C 0.03 > logs/candidate_TPF_${v}.out 2>&1
    echo "[watch] stack test done for ${v}"
  fi
done
