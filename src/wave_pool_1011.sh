#!/usr/bin/env bash
# Wave launcher for pool-level family generation (2026-10-11, no-quota day).
# Usage: PAR=4 bash src/wave_pool_1011.sh a
# Task list format: one job per line -> "<name>|<args...>"
set -u
cd /root/autodl-tmp/s6e10
PY=/root/miniconda3/envs/kaggle/bin/python
PAR="${PAR:-4}"
WAVE="${1:-a}"
TASKS="_wave_${WAVE}.txt"

TASKS="_wave_${WAVE}.txt"

if [ "$WAVE" = "a" ]; then
cat > "$TASKS" <<'EOF'
poolNN_g90_gandalf_pseudo|--model gandalf --features rank --top-members 90 --pseudo famBag --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 42
poolNN_g100_gandalf_rankAUC_pseudo_f777|--model gandalf --features rank_auc --top-members 100 --pseudo famBag --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 777
poolNN_g90_mnca_pseudo_f777|--model modernnca --features rank --top-members 90 --pseudo famBag --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 777
poolNN_g100_mnca_rankAUC_pseudo_f2024|--model modernnca --features rank_auc --top-members 100 --pseudo famBag --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 2024
poolNN_g90_ftt_rankAUC_pseudo_f42|--model ft_transformer --features rank_auc --top-members 90 --pseudo famBag --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 42
poolNN_soft90_resnet|--model resnet --features rank --top-members 90 --pseudo famBag --pseudo-conf 0.10 --pseudo-soft --objective squared_error --epochs 60 --ens 2 --folds-seed 42
poolNN_soft90_realm_rankAUC_f777|--model realm --features rank_auc --top-members 90 --pseudo famBag --pseudo-conf 0.10 --pseudo-soft --objective squared_error --epochs 60 --ens 2 --folds-seed 777
poolNN_cat100_pseudo_f42|--learner cat --features rank --top-members 100 --pseudo famBag --pseudo-conf 0.10 --folds-seed 42
EOF
elif [ "$WAVE" = "b" ]; then
cat > "$TASKS" <<'EOF'
poolNN_g90_resnet_soft_rankAUC_f2024|--model resnet --features rank_auc --top-members 90 --pseudo famBag --pseudo-conf 0.10 --pseudo-soft --objective squared_error --epochs 60 --ens 2 --folds-seed 2024
poolNN_g100_realmlp_huber_pseudo_f777|--model realmlp --features rank --top-members 100 --pseudo famBag --pseudo-conf 0.10 --objective huber --epochs 60 --ens 2 --folds-seed 777
poolNN_g100_resnet_both_pseudo_f777|--model resnet --features both --top-members 100 --pseudo famBag --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 777
poolNN_g90_realm_rankAUC_pseudo25_f42|--model realm --features rank_auc --top-members 90 --pseudo famBag --pseudo-conf 0.25 --epochs 60 --ens 2 --folds-seed 42
poolNN_g100_realm_rankAUC_pseudo_f777_big|--model realm --features rank_auc --top-members 100 --pseudo famBag --pseudo-conf 0.10 --epochs 100 --ens 3 --folds-seed 777
poolNN_g125_tabr_rankAUC_pseudo_f777|--model tabr --features rank_auc --top-members 125 --pseudo famBag --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 777
poolNN_g90_danet_rankAUC_pseudo_f2024|--model danet --features rank_auc --top-members 90 --pseudo famBag --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 2024
poolNN_g100_realmlp_rankAUC_pseudo_f2024_big|--model realmlp --features rank_auc --top-members 100 --pseudo famBag --pseudo-conf 0.10 --epochs 100 --ens 3 --folds-seed 2024
EOF
elif [ "$WAVE" = "c" ]; then
cat > "$TASKS" <<'EOF'
poolNN_ctx100_realm_rankAUC_pseudo_f777|--model realm --features rank_auc --top-members 100 --pseudo famBag3 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 777
poolNN_ctx90_resnet_rankAUC_pseudo_f2024|--model resnet --features rank_auc --top-members 90 --pseudo famBag3 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance" --epochs 60 --ens 2 --folds-seed 2024
poolNN_g100_realm_rankAUC_pseudoC_f777|--model realm --features rank_auc --top-members 100 --pseudo famBag3 --pseudo2 d25_poolNN25 --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 777
poolNN_g90_realmlp_rankAUC_pseudoC_f2024|--model realmlp --features rank_auc --top-members 90 --pseudo famBag3 --pseudo2 d25_poolNN25 --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 2024
EOF
elif [ "$WAVE" = "d" ]; then
cat > "$TASKS" <<'EOF'
poolNN_g100_realm_rankAUC_pseudoC_f2024|--model realm --features rank_auc --top-members 100 --pseudo famBag3 --pseudo2 d25_poolNN25 --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 2024
poolNN_g90_realmlp_rankAUC_pseudoC_f777|--model realmlp --features rank_auc --top-members 90 --pseudo famBag3 --pseudo2 d25_poolNN25 --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 777
poolNN_g100_resnet_rankAUC_pseudoC_f42|--model resnet --features rank_auc --top-members 100 --pseudo famBag3 --pseudo2 d25_poolNN25 --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 42
poolNN_g75_realm_rankAUC_pseudoC_f42|--model realm --features rank_auc --top-members 75 --pseudo famBag3 --pseudo2 d25_poolNN25 --pseudo-conf 0.10 --epochs 60 --ens 2 --folds-seed 42
EOF
elif [ "$WAVE" = "e" ]; then
cat > "$TASKS" <<'EOF'
poolNN_ctx100_realmlp_rankAUC_pseudo_f777|--model realmlp --features rank_auc --top-members 100 --pseudo famBag3 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 777
poolNN_ctx125_realm_rankAUC_rich_f2024|--model realm --features rank_auc --top-members 125 --pseudo famBag3 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes,Inflight wifi service,Online boarding,Seat comfort,Inflight entertainment,Cleanliness" --epochs 60 --ens 2 --folds-seed 2024
poolNN_ctx90_danet_rankAUC_pseudo_f42|--model danet --features rank_auc --top-members 90 --pseudo famBag3 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance" --epochs 60 --ens 2 --folds-seed 42
poolNN_ctx100_realm_rankAUC_rich_f42|--model realm --features rank_auc --top-members 100 --pseudo famBag3 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes,Inflight wifi service,Online boarding,Seat comfort,Inflight entertainment,Cleanliness" --epochs 60 --ens 2 --folds-seed 42
EOF
elif [ "$WAVE" = "f" ]; then
cat > "$TASKS" <<'EOF'
poolNN_ctxAll100_realm_rankAUC_pseudo_f777|--model realm --features rank_auc --top-members 100 --pseudo famBag3 --pseudo2 d25_poolNN25 --pseudo-conf 0.10 --extra-cols "Age,Flight Distance,Inflight wifi service,Departure/Arrival time convenient,Ease of Online booking,Gate location,Food and drink,Online boarding,Seat comfort,Inflight entertainment,On-board service,Leg room service,Baggage handling,Checkin service,Cleanliness,Departure Delay in Minutes,Arrival Delay in Minutes,Gender,Customer Type,Type of Travel,Class" --epochs 60 --ens 2 --folds-seed 777
poolNN_ctxAll75_realm_rankAUC_pseudo_f42|--model realm --features rank_auc --top-members 75 --pseudo famBag3 --pseudo2 d25_poolNN25 --pseudo-conf 0.10 --extra-cols "Age,Flight Distance,Inflight wifi service,Ease of Online booking,Online boarding,Seat comfort,Inflight entertainment,On-board service,Leg room service,Baggage handling,Checkin service,Cleanliness,Departure Delay in Minutes,Arrival Delay in Minutes,Gender,Customer Type,Type of Travel,Class" --epochs 60 --ens 2 --folds-seed 42
poolNN_ctx100_resnet_rankAUC_pseudo_f42|--model resnet --features rank_auc --top-members 100 --pseudo famBag3 --pseudo2 d25_poolNN25 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 42
EOF
elif [ "$WAVE" = "g" ]; then
cat > "$TASKS" <<'EOF'
poolNN_ctx100_realm_rankAUC_pseudo_f42|--model realm --features rank_auc --top-members 100 --pseudo famBag3 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 42
poolNN_ctx100_realm_rankAUC_pseudo_f2024|--model realm --features rank_auc --top-members 100 --pseudo famBag3 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 2024
EOF
elif [ "$WAVE" = "h" ]; then
cat > "$TASKS" <<'EOF'
poolNN_ctx75_realm_rankAUC_pseudo_f777|--model realm --features rank_auc --top-members 75 --pseudo famBag4 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 777
poolNN_ctx125_realm_rankAUC_pseudo_f777|--model realm --features rank_auc --top-members 125 --pseudo famBag4 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 777
poolNN_ctx90_realm_rankAUC_pseudo_f2024|--model realm --features rank_auc --top-members 90 --pseudo famBag4 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 2024
poolNN_ctx100_realmlp_rankAUC_pseudo_f2024|--model realmlp --features rank_auc --top-members 100 --pseudo famBag4 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 2024
poolNN_ctx100_resnet_rankAUC_pseudo_f777|--model resnet --features rank_auc --top-members 100 --pseudo famBag4 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 777
poolNN_ctx100_realm_rankAUC_pseudo_f42_s17|--model realm --features rank_auc --top-members 100 --pseudo famBag4 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 42 --seed 17
EOF
elif [ "$WAVE" = "i" ]; then
cat > "$TASKS" <<'EOF'
poolNN_ctx8_100_realm_rankAUC_pseudo_f777|--model realm --features rank_auc --top-members 100 --pseudo famBag4 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes,Departure Delay in Minutes,Gender" --epochs 60 --ens 2 --folds-seed 777
poolNN_ctx100_realm_rankAUC_pseudo_f777_s23|--model realm --features rank_auc --top-members 100 --pseudo famBag4 --pseudo-conf 0.10 --extra-cols "Type of Travel,Class,Customer Type,Age,Flight Distance,Arrival Delay in Minutes" --epochs 60 --ens 2 --folds-seed 777 --seed 23
EOF
else
  echo "only waves a/b/c/d/e/f/g/h/i defined so far" >&2; exit 2
fi

lancer() {
  local line="$1"
  local name="${line%%|*}"
  local args="${line#*|}"
  if [ -f "logs/${name}.json" ]; then echo "[skip] ${name}"; return 0; fi
  echo "[start] ${name} $(date +%H:%M:%S)"
  # eval so that quoted values inside $args (e.g. --extra-cols "Type of Travel,...")
  # survive the task-list round trip
  OMP_NUM_THREADS=4 eval "\"$PY\" src/pool_nn_stack.py --name \"$name\" $args" > "logs/${name}.out" 2>&1
  local rc=$?
  echo "[done] ${name} rc=$rc $(date +%H:%M:%S)"
}
export -f lancer
export PY

xargs -a "$TASKS" -d '\n' -P "$PAR" -I{} bash -c 'lancer "$@"' _ {} | tee "logs/wave_${WAVE}.log"
echo "[wave ${WAVE} finished] $(date +%H:%M:%S)"
