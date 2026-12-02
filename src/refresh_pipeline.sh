#!/usr/bin/env bash
# S6E10 迭代刷新流水线：抓新成员 -> 核验 -> 重建栈 -> 报告 CV
#
# 比赛期间每 1–2 天跑一次即可。不消耗提交次数。
#
# 用法：bash src/refresh_pipeline.sh
set -euo pipefail

ROOT=/root/autodl-tmp/s6e10
K=/root/miniconda3/envs/kaggle/bin/kaggle
PY=/root/miniconda3/envs/kaggle/bin/python
cd "$ROOT"

echo "=== [1/4] 扫描新的公开 OOF 数据集 ==="
$K datasets list -s "s6e10" --sort-by updated --page-size 30 2>&1 | head -20

echo
echo "=== [2/4] 扫描新的 notebook 产物 ==="
$K kernels list --competition playground-series-s6e10 --sort-by dateRun --page-size 25 2>&1 | head -20

echo
echo "=== [3/4] 现有成员清单与折一致性抽检 ==="
$PY - <<'EOF'
import numpy as np, pandas as pd, glob, os, sys
sys.path.insert(0, '/root/autodl-tmp/s6e10/src')
import s6e10_common as C
ours = sorted(glob.glob(f'{C.OOF}/*_oof.csv'))
print(f'    自训成员 OOF 文件: {len(ours)}')
npy = sorted(glob.glob('/root/autodl-tmp/s6e10/shared/oof_*.npy'))
print(f'    公开成员 OOF 数组: {len(npy)}')
f = np.load('/root/autodl-tmp/s6e10/shared/folds_seed42.npy')
g = pd.read_csv(C.INPUT/'train_folds.csv', usecols=[C.FOLD])[C.FOLD].to_numpy()
print(f'    公开库折与本项目折一致: {bool((f==g).all())}')
EOF

echo
echo "=== [4/4] 用现有成员池重建栈（嵌套验证） ==="
echo "    提示：成员清单在 logs/member_manifest.json，可用 jq 增补后调用："
echo "    $PY src/stack_lr.py --ours <...> --public <...> --out candidate_REFRESH --C 0.03"
echo
echo "完成。若有新成员：核验行数/有限性/重算 AUC，再补进 logs/member_manifest.json。"
