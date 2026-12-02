#!/usr/bin/env bash
# Full-context TabPFN variants — designed for a 24GB+ single GPU (A100 40/80G etc.).
# Sequence: 1-fold probe -> full 5-fold raw -> aux features -> original rows in context.
# Every run checkpoints per fold, so a restart costs at most one fold.
set -u
PY=/root/miniconda3/envs/kaggle/bin/python
cd /root/autodl-tmp/s6e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 0) quick probe: full context, single fold, n_est=1 -> validates that full context fits
if [ ! -f logs/tpf_probe_full.json ]; then
  $PY src/train_tabpfn_s6e10.py --name tpf_probe_full --seeds 0 --n-est 1 --ctx 0 \
    --save-mem 1 --kv int8 --fit-mode fit_with_cache --max-folds 1 \
    > logs/tpf_probe_full.out 2>&1
fi
echo "[chain] probe done"

# 1) full-context raw member (5 folds, n_est=4)
if [ ! -f logs/tpf5_full_raw.json ]; then
  $PY src/train_tabpfn_s6e10.py --name tpf5_full_raw --seeds 0 --n-est 4 --ctx 0 \
    --save-mem 1 --kv int8 --fit-mode fit_with_cache \
    > logs/tpf5_full_raw.out 2>&1
fi
echo "[chain] raw done"

# 2) aux-feature variant: same context but our auxiliary/original features appended
if [ ! -f logs/tpf5_full_aux.json ]; then
  $PY src/train_tabpfn_s6e10.py --name tpf5_full_aux --seeds 0 --n-est 4 --ctx 0 \
    --feats aux --save-mem 1 --kv int8 --fit-mode fit_with_cache \
    > logs/tpf5_full_aux.out 2>&1
fi
echo "[chain] aux done"

# 3) original real rows appended to every fold context
if [ ! -f logs/tpf5_full_og.json ]; then
  $PY src/train_tabpfn_s6e10.py --name tpf5_full_og --seeds 0 --n-est 4 --ctx 0 \
    --ogctx 1 --save-mem 1 --kv int8 --fit-mode fit_with_cache \
    > logs/tpf5_full_og.out 2>&1
fi
echo "[chain] og done"

# 4) stack check for each finished variant (honest nested CV)
$PY src/stack_lr.py --ours lgbm_v4_reg lgbm_v4_reg_b lgbm_v4_profile_orig lgbm_v4_seed7 \
  lgbm_v4_seed202 lgbm_v4_origrows_w100 lgbm_v4_noorig hgb_v4_orig hgb_v1 lgbm_lr_family \
  et_family lgbm_omfeat pseudo_w1 pseudo_w03 realmlp_dem tabm_ours realmlp_hisFE \
  realmlp_f10_5seed tabm_hisFE realmlp_f10_pseudoSafe realmlp_f10_ps6ep realmlp_f10_psR \
  --public a b c d e f g h i j k l m n z dem tpf_tabpfn_full_raw tpf_tabpfn_full_raw_s1 \
  tpf_tabpfn_catfd tpf_tabpfn_catfd_s1 tpf_tabpfn_catfd10 tpf_tabpfn_te tpf_tabpfn_te4 \
  tpf_tabicl_full_raw arh_lgb_5f arh_xgb_5f arh_cat_5f arh_realmlp_5f thr_xgb thr_realmlp \
  thr_catboost mg_lgb mg_xgb mg_cat mg_realmlp_s42 mg_realmlp_s7 mg_realmlp_s123 \
  mg_realmlp_fa4_s42 mg_realmlp_fa4_s7 mg_realmlp_fa4_s123 mg_realmlp_v4_s42 mg_realmlp_v4_s7 \
  mg_realmlp_v4_s123 mg_lgb_route mg_lgb_ogteach mg_realmlp_og_s42 mg_realmlp_og_s7 \
  mg_realmlp_v4og_s42 mg_realmlp_v4og_s7 mg_cat_ctr mgh_lgb mgh_xgb mgh_cat mgh_realmlp \
  goj_xgb_v3 goj_xgb_v3_s1 goj_xgb_v3_d10 goj_xgb_v4_tuned goj_lgb_v3 goj_cat_v3 \
  goj_realmlp_pub goj_realmlp_pub_s1 goj_realmlp_pub_s2 goj_realmlp_og goj_realmlp_v4 \
  goj_realmlp_v4_s1 goj_realmlp_v4_s2 goj_realmlp_fa goj_realmlp_fa_s7 goj_realmlp_fa_s123 \
  goj_realmlp_v4fa goj_deepfm_v1 goj_xgb_vb goj_cat_vb goj_lgb_vb goj_cat_ctr goj_cat_ctr3 \
  goj_cat_ctr5 goj_glm_xgb goj_glm6_xgb goj_xgb_auxev goj_xgb_auxall goj_lgb_auxall \
  goj_realmlp_fa_aux goj_realmlp_fa_aux_s2 goj_lgb_vb_ogev goj_realmlp_fa_auxog \
  goj_realmlp_fa_aux3 goj_realmlp_pub_aux goj_realmlp_fa_auxogev goj_lgb_vb_aux \
  goj_deepfm_rawaux --out anchor114 --C 0.03 --emit-member > logs/anchor114_emit.out 2>&1

for v in tpf5_full_raw tpf5_full_aux tpf5_full_og; do
  if [ -f oof/$v_oof.csv ] && [ -f submissions/$v.csv ]; then
    $PY src/stack_from_log.py --base logs/stacklr_candidate_TABPFN114.json --add-ours $v \
      --out candidate_TPF_$v --C 0.03 > logs/candidate_TPF_$v.out 2>&1
    echo "[chain] stack check done for $v"
  fi
done
echo "[chain] all done"
