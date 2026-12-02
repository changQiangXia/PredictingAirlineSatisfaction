#!/usr/bin/env bash
# Three "new-direction" LGBM variants on the best known LGBM recipe (v4 + TE +
# orig features, strong regularisation). Sequential so they never compete for
# the 10 CPU threads.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10

COMMON="--model lgbm --features v4 --te-cols flight_distance --orig-features \
--lr 0.02 --max-depth 6 --feature-fraction 0.4 --min-child-samples 200 --l2 20 --threads 8"

# 1) DART boosting: dropout in the boosting process -> different error structure
$PY src/run_cv.py $COMMON --name lgbm_v4_dart --leaves 64 \
  --param boosting=dart drop_rate=0.1 skip_drop=0.5 max_drop=50 \
  > logs/lgbm_v4_dart.out 2>&1

# 2) Extra-trees split randomisation
$PY src/run_cv.py $COMMON --name lgbm_v4_xt --leaves 64 \
  --param extra_trees=true \
  > logs/lgbm_v4_xt.out 2>&1

# 3) Piecewise-linear leaves: a different function class from axis-aligned trees
$PY src/run_cv.py $COMMON --name lgbm_v4_lt --leaves 31 \
  --param linear_tree=true linear_lambda=1.0 \
  > logs/lgbm_v4_lt.out 2>&1

echo "[batch] done"
