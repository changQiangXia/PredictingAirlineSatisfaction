# 下次开工的交接单（2026-10-05 收工）

## 一句话状态

**当前最强候选 = `submissions/candidate_AUXPS138.csv`**
- nested CV = **0.962180**（138 成员；此前锚 0.962015，累计 **+1.65e-4**，全部过 5/5 折 + ≥2SE）
- **公榜 0.96175（并列第 2–3 名；榜首 0.96176）**，ref 56850966，已提交
- SHA256 前缀 `218b87c9ca257d02`，格式体检 PASS

## 今日（10-05）净结果

| 步骤 | CV | 公榜 |
| --- | --- | --- |
| 锚（TABPFN114，114 自训/公开成员 LR 栈） | 0.962015 | 0.96171 |
| + sachith7 公开 22 成员库（CH136/137） | 0.962127 | 0.96170 |
| + aux_ev × 栈教师蒸馏 RealMLP（**AUXPS138**） | **0.962180** | **0.96175** |

提交用量：今日 4/10；累计 16 发。

## 已验证有效的三个方向（下次优先复用）

1. **公开 OOF 生态**：`sachith7/s6e10-stack-oof-predictions`（22 成员，折结构与我们的完全一致，逐位可复算）→ +2.7e-5。
2. **栈教师蒸馏**（S5E10-5th 配方）：`stack_lr --emit-fold-pseudo`（**折安全**：第 k 折伪标签来自没见过第 k 折的栈）→ `realmlp_full_fe.py --pseudo-prefix ...`
   → 单模 0.961617（史上最强），入栈 +8e-5。
3. **aux_ev 特征**（公开库的"由其余 20 列预测每个评分期望值"，与我们 `om_*` 相关仅 0.61–0.87）→ 与蒸馏合体再 +5.3e-5。

## 今日已关闭（勿重复）

- 39 个"评分×人群类别"交叉（同参数消融 **−1.16e-4**，1/5 折为正；入栈 +6e-6 REJECT）
- LGBM/CatBoost 家族蒸馏入栈（−4e-6 / −2.8e-5）
- 二代/三代蒸馏（更强教师不加分，学生几乎相同）
- 全上下文 TabPFN 四变体（catfd10/kitchen/te6/fast，均 REJECT；成员最强 0.961178）
- NNLS/Lasso 稀疏融合（−0.0007 / −0.0019）、rank 空间（−0.001）、AUC-direct、残差提升（LGBM/CatBoost 两版）
- 讨论区"Cleanliness 漂移"（我们复算 KS p=0.084，证伪）

## 环境与工具（都在盘上，重启即可用）

- `src/kaggle_submit_fixhost.py`：**提交必用**（本机 `www.googleapis.com` 不可达，自动改写为 `storage.googleapis.com`；3–7 秒传完）
- `run_cv.py --cat-gpu`：CatBoost GPU（64 类别列 CTR：CPU 1.5h/未出一折 → GPU **8.8 分钟/5 折**）
- `run_cv.py --auxev-features` / `--pseudo-prefix`；`realmlp_full_fe.py --auxev/--feat-table/--pseudo-prefix`
- `stack_lr.py --emit-member/--emit-fold-pseudo/--fold-file`；`compare_stacks.py`（5/5 折 + 2SE 判据）
- `kaggle competitions topics list/show`（**discussion 要这样读**，`topic-messages` 是退化别名）
- 文档：`EXPERIMENTS.md`（5.1–5.50）、`docs/FINAL_PORTFOLIO.md`、`docs/SSH_KEEPALIVE.md`

## 明天下一步的候选（按期望值排序，均未做完）

1. **aux_ev 蒸馏的多种子强化版**（5 seed 而不是 3 seed）→ 预计单模 +3~5e-5，入栈期望 +1e-5 级。
2. **XGB 家族 × aux_ev × 蒸馏**（需先 `pip install xgboost`，本机 xgboost 未装成；期望值≈LGBM 版，低）。
3. **等新的公开 OOF/成员库**（今天 sachith7 那批证明"别人发的新库"是唯一低成本高回报来源）——每天扫一次 `datasets list -s s6e10 --sort-by updated` 与 `topics list`。
4. 若排行榜出现新分带（>0.96180），再评估是否需要新的模型家族（当前我们 3 席并列第 2–3）。

## 关机注意

- 所有成员/提交/日志都在 `/root/autodl-tmp/s6e10`（数据盘），关机不丢；
- 无后台进程残留（已确认），GPU 空闲；
- 复现凭证：`logs/stacklr_candidate_AUXPS138.json`（138 个成员名单 + 权重）+ `submissions/final_candidate_table.csv`（含 SHA256）。
