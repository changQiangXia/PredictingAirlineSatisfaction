#!/usr/bin/env bash
# Run a full-context TabPFN variant, one fold per process (VRAM released between
# folds), then merge the five per-fold pieces into one member.
#   NAME=tpf5_catfd10 PARTS=catfd10 bash src/run_tpf_variant_folds.sh
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NAME="${NAME:-tpf5_variant}"
PARTS="${PARTS:-}"
N_EST="${N_EST:-1}"
FEATS="${FEATS:-raw}"
OGCTX="${OGCTX:-0}"
MODEL="${MODEL:-main}"
FOLDS="${FOLDS:-0 1 2 3 4}"
FOLD_FILE="${FOLD_FILE:-train_folds.csv}"

EXTRA=""
[ -n "$PARTS" ] && EXTRA="--parts $PARTS"
[ "$OGCTX" = "1" ] && EXTRA="$EXTRA --ogctx 1"
[ "$MODEL" != "main" ] && EXTRA="$EXTRA --model $MODEL"

for k in $FOLDS; do
  if [ ! -f logs/${NAME}_f${k}.json ]; then
    $PY src/train_tabpfn_s6e10.py --name ${NAME}_f${k} --seeds 0 --n-est ${N_EST} \
      --ctx 0 --save-mem 1 --kv int8 --fit-mode fit_with_cache --feats ${FEATS} ${EXTRA} \
      --fold-file ${FOLD_FILE} --fold-list ${k} > logs/${NAME}_f${k}.out 2>&1
  fi
  echo "[tpf] ${NAME} fold ${k} done"
done

NAMES=""
for k in $FOLDS; do NAMES="$NAMES ${NAME}_f${k}"; done
$PY src/merge_chunks.py --names $NAMES --out ${NAME} > logs/merge_${NAME}.out 2>&1
echo "[tpf] ${NAME} merged"
