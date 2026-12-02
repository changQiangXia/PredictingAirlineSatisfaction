# Competition Card — Kaggle Playground S6E10

建立时间：2026-10-04（阶段 1 事实底座）

## 1. 任务与目标

| 项目 | 内容 |
| --- | --- |
| 比赛 | Playground Series - Season 6, Episode 10 |
| 标题 | Predicting Airline Satisfaction |
| 链接 | https://www.kaggle.com/competitions/playground-series-s6e10 |
| 类型 | 二分类（概率输出） |
| 指标 | **ROC AUC**（官方 Evaluation 页原文） |
| 提交格式 | `id,satisfaction`（概率，非 0/1 标签） |
| 截止 | 2026-10-31 23:59 UTC（还剩约 27 天） |
| 奖励 | Swag（无奖金） |
| 许可证 | CC BY 4.0 |
| 队规模上限 | 3 |
| 每日提交上限 | 10（当前今日已用 0，终生 0） |

## 2. 数据

| 文件 | 行数 | 大小 | 说明 |
| --- | --- | --- | --- |
| train.csv | 699,635 | 67.2MB | 22 特征 + 目标 `satisfaction` |
| test.csv | 299,844 | 27.2MB | 同样 22 特征，无目标 |
| sample_submission.csv | 299,844 | 8.1MB | 常量基线 0.44357（= 训练正例率） |

**目标分布**：`True` 310,339 / 699,635 = **44.36%** 正例，类别较均衡。

**缺失**：全表只有 `Arrival Delay in Minutes` 有 292 个空值（占 0.04%）。

**特征分组**：

- 13 个有序问卷评分（0–5）：Inflight wifi service、Departure/Arrival time convenient、Ease of Online booking、Gate location、Food and drink、Online boarding、Seat comfort、Inflight entertainment、On-board service、Leg room service、Baggage handling、Checkin service、Cleanliness
  - 注意：`Baggage handling` 只出现 1–5，**没有 0**；其余 12 列有 0
- 连续：`Age`、`Flight Distance`、`Departure Delay in Minutes`、`Arrival Delay in Minutes`
- 类别：`Gender`（Female/Male）、`Customer Type`（Loyal/disloyal）、`Type of Travel`（Business/Personal）、`Class`（Business/Eco Plus/Eco）

## 3. 排行榜现状（public LB 快照 2026-10-03）

- 榜上 **548 队**；榜首 0.96165，榜尾 0.5（常量提交）。
- **分数极度扎堆**（命中 S2 症状"公开榜分数扎堆、微差无信息"）：

| 分位 | 名次 | 分数 |
| --- | --- | --- |
| top 1% | 5 | 0.96161 |
| top 2% | 10 | 0.96159 |
| top 3% | 16 | 0.96155 |
| **top 4%** | **21** | **0.96153** |
| top 5% | 27 | 0.96152 |
| top 10% | 54 | 0.96135 |
| top 25% | 137 | 0.96102 |
| top 50% | 274 | 0.95897 |

- **目标线**：前 4% ⇒ 名次 ≤ 21，public LB ≈ **0.9615**。
- 整个前 4% 区间只有 0.00013 AUC 宽；rank 22–32 有 11 队同分 0.96152。

## 4. 规则要点

- 通用条款 §6 原文："The use of external data and models is acceptable unless specifically prohibited by the Host."
- 通读 Competition-Specific Rules 未发现对本数据集/原始数据集的额外禁止条款。
- 结论：**外部数据（含原始 Airline Passenger Satisfaction 数据集）在规则上可用**；但需自行评估"reasonably accessible / minimal cost"（公开 Kaggle 数据集满足）。
- 每个账号只能提交自己账号的提交（不得多账号）。

## 5. 公开情报（含证据分级）

| 来源 | 结论 | 证据等级 |
| --- | --- | --- |
| 话题 745098 | 配对 CV（3 seeds）+ 随机特征噪声地板：原数据集行**降低** CV 约 0.00038；Flight Distance 数字特征**提升**约 0.00036；评分转类别、填充 Arrival Delay、服务均值特征均在噪声内。局限：树模型封顶 100 轮，多数拟合触顶 | 自述（数字未独立复算；有方法学瑕疵） |
| 话题 745555 | 5 折 OOF AUC 0.96111 / public LB 0.96059。Top LGBM 特征：target-encoded Flight Distance、原始数据集导出特征（orig_logit、orig_proba）、route profile。集成增益很小 | 自述 |
| 话题 745106 | 移除全部 13 个评分特征 AUC 降约 0.086；移除延误特征只降 0.0003；Online boarding 单特征 AUC 0.854，但从全模型移除它只损失约 0.0006（信号被其他评分部分覆盖） | 自述 |
| 话题 744830 | Type of Travel 与 Class 是主要信号；Online Boarding / Inflight Entertainment 在评分中区分度最高；Arrival Delay 与 Departure Delay 相关 0.84 | 自述 |
| 话题 744809 | 声称 0 分是结构性 "N/A" 而非"最差"（0 的满意度远高于 1）；声称 Cleanliness 存在 train/test 分布漂移（p=0.0376） | 自述 + **被投 -1**，社区存疑；p 值在大样本下意义有限，需自测 |

**公开 notebook 水平参考**：一个内容完整的公开方案（路由画像 + target encoding + 原始数据特征 + LGBM/XGB 3×5 折集成）拿到 public LB 0.96059，约在 top 25–30%。到 top 4% 还差约 0.001 AUC。

## 6. 当前状态

- 数据已下载、解压、只读存放在 `input/`。
- 本机 GPU：RTX 3080 Ti 12GB；cgroup 配额 10 CPU / 48GB RAM。
- **环境缺口（阻塞项）**：base 与 kaggle 两个 conda 环境都缺 `pandas`，且都没有任何梯度提升库。详见下方待办。

## 7. 待办

1. 【需用户操作】安装建模依赖：`pandas`、`scikit-learn`、`lightgbm`、`xgboost`、`catboost`、`optuna`。
2. 建固定折（5 折分层，固定 seed）并落盘为 fold 列，作为后续所有实验的统一比较面。
3. metric-correct baseline：本地复现 ROC AUC，跑通 LGBM 基线并产出 OOF + 合法提交文件。
4. 按 expected gain / hour 排序做特征工程，每条过同折对照。
5. 三次提交机会：见计划。
