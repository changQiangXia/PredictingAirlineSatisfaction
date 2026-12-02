#!/usr/bin/env bash
# Full-context TabPFN raw member, one fold per process (VRAM fully released
# between folds), then merged into a single member.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for k in 0 1 2 3 4; do
  if [ ! -f logs/tpf_full_raw_f${k}.json ]; then
    $PY src/train_tabpfn_s6e10.py --name tpf_full_raw_f${k} --seeds 0 --n-est "${N_EST:-1}" \
      --ctx 0 --save-mem 1 --kv int8 --fit-mode fit_with_cache \
      --fold-file train_folds.csv --fold-list ${k} > logs/tpf_full_raw_f${k}.out 2>&1
  fi
  echo "[tpf] fold ${k} done"
done

$PY src/merge_chunks.py --names tpf_full_raw_f0 tpf_full_raw_f1 tpf_full_raw_f2 tpf_full_raw_f3 tpf_full_raw_f4 \
  --out tpf5_full_raw > logs/merge_tpf_full_raw.out 2>&1
echo "[tpf] merged"
