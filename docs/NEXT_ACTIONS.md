# 公榜反馈后的行动预案 v2（2026-10-11 11:45 CST 更新）

> 当前主提交 = `famBag4`（盲折 0.9629030，5/5 折优于上一代，md5 `7d44595ef044b9e65a5c10c59dfe1b55`）。
> 备选线 = `mix_ctx25`（0.9627029，ρ=0.99977，复现历史有效机制）、`famBag4_mix50`（0.9628030）。
> 历史事实：顶部 7 条提交的 OOF 与公榜相关 **0.018**（微差不迁移）；唯一干净的正向证据是
> `d25 → d25_poolNN25`（25% 剂量 → +1e-5）。

## 分支 A：`famBag4` ≥ 0.96195（汤的结构可迁移）

1. 补交 `mix_ctx25`（同剂量对照：单家族 vs 整汤）与 `famBag4_mix50`（剂量律）；
2. 恢复每日家族扩产（ctx 系列 × seed/子集、共识伪标），每天重建一代汤，按"5/5 折优 + guard"入选；
3. 目标：把公榜从 0.96195 推到 0.96205+（即 #3 → #2 区间）。

## 分支 B：0.96190–0.96195（部分迁移）

1. 优先用**中等剂量**形态（`famBag4_mix50`、`mix_ctx50`）而不是纯结构；
2. 停止追新结构，把算力放在"让汤更稳"（更多 seed/折分裂 → 派生超家族 → 下一代汤）；
3. 每天最多 2 发实测，其余额度留给收官。

## 分支 C：≈0.96189（无迁移，公榜饱和）

1. 判定"公榜对任何新结构均无响应"→ 停止在结构层投入；
2. 收官改为**私榜对冲**：Final Submission 双席 = ①诚实 OOF 最强（`famBag*`）②最稳（`mix_soup50`/锚点族最新版）；
3. 记录负结果到 `EXPERIMENTS.md`（本场第二次确认"公榜不敏感"）。

## 固定动作（每次提交）

1. `python src/verify_candidate.py --names <候选>`（guard + md5 + 文件级 OOF + ρ + 袋内无 boost 检查）；
2. `timeout 600 python src/kaggle_submit_fixhost.py --competition playground-series-s6e10 --file submissions/<候选>.csv --message "..."`；
3. 60–90 秒后取分并回填 `EXPERIMENTS.md`；
4. 按上面分支更新下一步。

---

# （历史）公榜反馈后的行动预案（2026-10-11 早间版）

> 用法：提交 `famBag`（或阶梯中的任意候选）后，按分数落在哪个分支，直接执行对应段落。
> 所有候选的 md5 见 `docs/MORNING_BRIEF_2026_10_11.md`；工具用法见 `docs/PLAYBOOK.md`。

## 基准点

| 参照 | 分数 |
| --- | --- |
| 我们当前公榜最优 | **0.96189**（`d25_poolNN25`，OOF 0.9625707） |
| 待打主力 `famBag` | OOF 0.9629081（诚实≈0.96288+） |
| 前排 | #4 0.96193 / #3 0.96200 / #2 0.96201 / #1 0.96243（疑似公榜拟合） |

## 分支 A：`famBag` ≥ 0.96195（迁移率成立）

**结论**：汤路线确认，噪声/剂量均安全。

1. 立刻提交 `famBest`（0.9629079）与 `boostNN_top125_realm_f777`（提升视图）做同族对照；
2. 按 `src/fam_bag.py` 扩池（再加 6–10 个家族，见"扩池清单"），重跑袋装选择 → 新 `famBag2`；
3. 若 `boostNN_*` 也 ≥ `famBag`，则**提升视图是下一阶段主线**：
   以 `famBag2` 作额外列，重训 3–5 个提升视图家族（不同架构/子集），再袋装。

## 分支 B：0.96190 ≤ `famBag` < 0.96195（小幅迁移）

1. 提交 `famBest` 与 `famK4`（复杂度阶梯）定位"是否越简越好"；
2. 若 `famK4` > `famBag` → 后续一律用 **4–5 家族的简版袋装**（`src/fam_bag.py` 改 gate/rounds 即可）；
3. 同时启动"提升视图 × 简单汤"的组合（把 `famK4` 作额外列）。

## 分支 C：`famBag` ≈ 0.96189（无迁移，OOF 陷阱重现）

**结论**：家族汤在公榜上不迁移 → 回到已被验证的"小剂量注入"形态。

1. 用 `src/ladder.py --anchor <当前公榜最优> --families <汤的7家族> --doses 0.10 0.20 0.30 --tag rescue`
   生成**小剂量阶梯**（0.10/0.20/0.30），先打 0.10；
2. 若 0.10 也 ≤ 0.96189 → 说明本场公榜对任何新结构均不敏感，转入**私榜对冲**：
   保留 2 席给"核心型"（0.96189 那发）与"新型"（`famBag`）各一；
3. 停止在混合层继续投入，把剩余时间用于**成员层**（新模型族）或等待新公开资源。

## 扩池清单（分支 A/B 用，按预期增益排序）

| 家族配方 | 命令要点 |
| --- | --- |
| realm × top75/125 × rank_auc × pseudo × f42 | `--model realm --features rank_auc --top-members 75 --pseudo famBag --folds-seed 42` |
| realmlp × top125 × rank_auc × pseudo × f2024 | `--model realmlp --features rank_auc --top-members 125 --pseudo famBag --folds-seed 2024` |
| resnet × top100 × rank_auc × pseudo × f777 | `--model resnet --features rank_auc --top-members 100 --pseudo famBag --folds-seed 777` |
| 提升视图：realm/realmlp × top100 × rank_auc × `--extra-pred famBag` | 见 `--extra-pred` |

> 注意：任何**含 `--extra-pred`（提升视图/以汤为输入）的家族不得进入袋装池**（OOF 会泄漏放大，
> `family_select.py`/`fam_bag.py` 已内置 `'boost' in name` 排除；新命名务必含 `boost`）。

## 每次提交的固定动作

1. `md5sum` 核对候选文件；
2. `src/guard_submission.py --submission … --sample input/sample_submission.csv`；
3. `src/kaggle_submit_fixhost.py`（域名修复）提交；
4. 记录到 `EXPERIMENTS.md`（分数、时间、结论）；
5. 按上面分支更新下一步。
