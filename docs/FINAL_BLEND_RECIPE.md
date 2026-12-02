# 最终混合配方（可复现）—— 2026-10-09 21:50 CST

## 结论

**`submissions/blend_opt7.csv`（= `blend_opt8` = `blend_opt9`）**

- OOF AUC **0.9625347**（本场最高；松解单模 0.9623599，最强单体 relup@C0.3 0.9624902）
- 嵌套验证（权重在 4 折上重选、第 5 折评估）：**+6.28e-5，SE 1.26e-5，4.97 SE，5/5 折为正**
- 公榜：同轴简化版 `blend_final` 实测 **0.96186**（我们历史最优 0.96185）
- 与 `blend_final` 秩相关 0.9993；与纯松解单模 `megaT` 0.9984

## 配方（6 个组件，秩空间加权）

| 权重 | 组件文件 | 组件含义 |
| --- | --- | --- |
| 0.406 | `submissions/gpu_sq10_c03.csv` | 干净 292 池 + **10 个平方项**(最强成员标准化 logit 的 z²) + GPU 收敛栈 C=0.3 |
| 0.248 | `submissions/stack_lgbm2_member.csv` | **LightGBM 元学习器**（600 树 / 31 叶 / colsample 0.3 / λ=30） |
| 0.189 | `submissions/gpu_tanh_c01.csv` | 干净 292 池 + **10 个 tanh 项** + 收敛栈 C=0.1 |
| 0.069 | `submissions/stack_rank_member_member.csv` | **秩空间** LogisticRegression 元学习器（C=0.03） |
| 0.044 | `submissions/gpu_cube10_c01.csv` | 干净 292 池 + **10 个立方项 z³** + 收敛栈 C=0.1 |
| 0.044 | `submissions/gpu_sq15_c01.csv` | 干净 292 池 + 平方项(top-15) + 收敛栈 C=0.1 |

合成方式：对每个组件先做**百分位秩变换**（`rankdata(x)/n`），再按上表权重线性相加，最后再秩变换一次作为提交。
实测秩平均（0.9625347）≫ logit 平均（0.9623107），所以必须用秩空间。

## 复现命令

```bash
cd /root/autodl-tmp/s6e10
/root/miniconda3/envs/kaggle/bin/python src/blend_opt.py --out blend_repro --iters 500 --alpha 0.25
# 该脚本从 src/blend_opt.py 的 POOL 中读取全部 27 个候选组件，
# 用 Caruana 随机+坐标精修在 OOF 上搜权重（从不使用公榜），输出 submissions/blend_repro.csv
# 期望：OOF 0.9625347，权重与本文件一致
```

## 为什么有效（机制）

1. **不是"更强单体"，而是"更独立的误差"**：入选组件与主组件的秩相关只有
   **0.985（树元学习器）/ 0.975（秩空间）/ 0.9919（立方项）**，而我们平时的候选互相 0.9995+；
2. 因此**秩平均真的降方差**：混合比最强单体高 +4.5e-5，且嵌套验证确认不是搜权重吃噪声；
3. **同族组件加不进去**：27 个组件里，凡是与已选方向高度重合的（relup3/mixnonl/abs10/sgnsq/更多元折种子/袋装/污染池/15 折/剔除最强成员）
   权重全为 0 —— 这是"收敛"的直接证据。

## 一键体检（提交前必跑）

```bash
/root/miniconda3/envs/kaggle/bin/python src/guard_submission.py \
    --submission submissions/blend_opt7.csv --sample input/sample_submission.csv
# 期望 [result] PASS
```
