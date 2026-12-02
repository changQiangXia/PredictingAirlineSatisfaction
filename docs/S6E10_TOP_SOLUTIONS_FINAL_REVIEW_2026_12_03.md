# Playground S6E10 赛后公开方案复盘

快照时间：2026-12-03 UTC  
比赛：`playground-series-s6e10`  
任务：Airline Passenger Satisfaction 二分类  
指标：ROC AUC

## 0. 结论先行

本场真实分水岭来自**数据生成机制**，并非又一轮模型堆叠。进入 private 前四的队伍，公开方案核心全部指向生成式或类生成式建模：GPT-2 的 target-first 似然分类、AO-ARM、GenPure、ModernBERT 自监督预训练。普通 GBDT、TFM 与公开 OOF 堆叠把分数推到约 `0.9623–0.9625`。生成式路线进一步推到 `0.9630+`。

本队最终 private 分数 `0.96212`，private 名次 1035。public 名次 43。公榜到私榜下滑 992 位。这个结果与“按 public 微差选提交”直接相关。

本队账户内 private 表现最好的历史提交为 `clean247_096188.csv`，private `0.96237`，public `0.96188`。这组数据说明：低 public 的 CV 栈在本场私榜表现更稳。我们后来围绕 `a03` 的公榜锚点做了多轮 `0.96223–0.96225` 候选，这些候选 private 落在 `0.96205–0.96212` 区间。

## 1. 最终结果与榜单反转

### 1.1 Private 前 10

| Private 名次 | 队伍 | Public 名次 | Public AUC | Private AUC |
| ---: | --- | ---: | ---: | ---: |
| 1 | Chris Deotte | 7 | 0.96261 | **0.96318** |
| 2 | Prior | 9 | 0.96252 | **0.96308** |
| 3 | Christoffer Thimsen | 11 | 0.96241 | **0.96306** |
| 4 | Ole-Jakob | 14 | 0.96236 | **0.96304** |
| 5 | Abdelrahman mohsen | 10 | 0.96242 | **0.96292** |
| 6 | srikalyan | 12 | 0.96238 | **0.96280** |
| 7 | UIT - Loc & An | 403 | 0.96213 | **0.96263** |
| 8 | Maher el Ouahabi | 541 | 0.96199 | **0.96262** |
| 9 | Fritz Cremer | 8 | 0.96260 | **0.96259** |
| 10 | Vivillon | 37 | 0.96226 | **0.96254** |

### 1.2 Public top 10 的 private 落点

| Public 名次 | 队伍 | Private 名次 | Public AUC | Private AUC |
| ---: | --- | ---: | ---: | ---: |
| 1 | nammovuivui | 426 | 0.96473 | 0.96236 |
| 2 | Masaya Kawamata | 539 | 0.96451 | 0.96233 |
| 3 | Ahmet Bugrahan ALTUNOK | 58 | 0.96446 | 0.96239 |
| 4 | Token it easy - LAB7 | 300 | 0.96375 | 0.96237 |
| 5 | Gray Robertson | 436 | 0.96319 | 0.96236 |
| 6 | Aurrog | 394 | 0.96284 | 0.96236 |
| 7 | Chris Deotte | 1 | 0.96261 | **0.96318** |
| 8 | Fritz Cremer | 9 | 0.96260 | 0.96259 |
| 9 | Prior | 2 | 0.96252 | **0.96308** |
| 10 | Abdelrahman mohsen | 5 | 0.96242 | 0.96292 |

### 1.3 榜单反转统计

完整 3735 支计分队伍中，public 与 private 分数相关系数为 `0.96465`，名次相关系数为 `0.96301`。整体相关性看似较高。榜单头部的反转幅度远高于这个数字。

| 观察范围 | 结果 |
| --- | --- |
| Public top 10 | Private 名次中位数 179，最差 539 |
| Public top 20 | Private 名次中位数 213，4 队落在 1000 名之后 |
| Public top 50 | Private 名次中位数 729，18 队落在 1000 名之后 |
| Private top 10 | Public 名次中位数 11.5，最差 541 |
| 本队 | Public 43，Private 1035 |

这份分布证明：公榜顶部的高分包含大量探榜收益。终榜回落属于系统性现象。

## 2. 公开方案覆盖情况

Leaderboard 公开 write-up 覆盖 12 支队伍。Top 2、Top 3、Top 6、Top 8、Top 10 的独立 write-up 缺失。Top 2 与 Top 10 有成员公开产物，可用于判断方法方向。

| Private 名次 | 队伍 | 公开材料 | 可确认程度 |
| ---: | --- | --- | --- |
| 1 | Chris Deotte | 官方 write-up、GPT TFM 数据、讨论帖 | 高 |
| 2 | Prior | Leaderboard write-up 缺失；成员有 TabPFN 公开 starter | 中 |
| 3 | Christoffer Thimsen | 未找到 S6E10 公开 write-up 或 kernel | 低 |
| 4 | Ole-Jakob | 官方 write-up、AO-ARM notebook | 高 |
| 5 | Abdelrahman mohsen | 官方 write-up | 高 |
| 6 | srikalyan | 未找到 S6E10 公开方案 | 低 |
| 7 | UIT - Loc & An | 官方 write-up | 高 |
| 8 | Maher el Ouahabi | Leaderboard write-up 缺失；账户公开 kernel 偏 ARC 赛道 | 低 |
| 9 | Fritz Cremer | 官方 write-up | 高 |
| 10 | Vivillon | 团队成员 ewtherka 公开 family-wise stack kernel | 中 |
| 11 | MILANFX | 官方 write-up | 高 |
| 25 | Vedant Singhal | 官方 write-up | 高 |
| 28 | Tilii - Aryan - Will | 官方 write-up | 高 |
| 29 | Alexdruso | 官方 write-up | 高 |
| 33 | Liam O’Brien | 官方 write-up | 高 |
| 55 | Hasan Cömert | 官方 write-up | 高 |

## 3. 冠军方案：GPT-2 target-first

Chris Deotte 的核心模型读入整行表格文本。标签写在最前面。模型计算：

```text
log P(features | satisfied=True)
- log P(features | satisfied=False)
+ log prior_odds
```

关键步骤：

| 环节 | 配置 |
| --- | --- |
| 基座 | GPT-2 small，124M 参数 |
| 原始数据预热 | 129,880 行原始调查数据写作 `column is value` |
| 预热轮次 | 60 epochs 优于 8 epochs，约有 `+1.2e-3` |
| 比赛数据微调 | 目标放首位，21 个特征随机排列，8 epochs |
| 训练参数 | AdamW，lr `5e-5`，batch 32，bf16 |
| 推理 | True 与 False 各算一次 likelihood |
| 特征顺序 | 30 个随机顺序，使用 log-sum-exp 合并 |
| 单模 OOF | `0.96242` |
| 单模 Public | `0.96189` |

这个单模 public 分数已经追平 245 个公开 OOF/test pair 的 LR 栈。加入 245 对公开预言后，单个 GPT 模型把栈从 CV `0.96218`、public `0.96186` 推到 CV `0.96266`、public `0.96223`。继续加入 GPT-2 large、target-anywhere、medium 后，259 对模型栈达到 CV `0.96290`、public `0.96262`、private `0.96318`。

最终 LR 中，10 个 GPT pair 大约承担 80% 输出。245 个公开 pair 的主要价值从“提供答案”转为“抵消共同误差”。

数据生成器证据：

| 证据 | 现象 |
| --- | --- |
| GPT-2 tokenizer | 3 位距离常为单 token，4 位距离拆成两个带共同前缀的 token |
| 采样参数 | temperature `0.7`、top-k 50 复现 train/test 分布变形 |
| 标签位置 | 标签首位可复现训练集满意率 |
| 路线结论 | 数据特征由 GReaT 类 GPT-2 生成器逐 token 写出 |

这解释了 target-first 的优势：它直接模拟生成器写出当前行的概率，并非仅为普通判别器。

来源：[1st Place - TFMs and LLMs with tabular data](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/1st-place-tfms-and-llms-with-tabular-data)

## 4. 第 4 名：AO-ARM

Ole-Jakob 构建 any-order autoregressive transformer。给定满意标签，模型学习每个特征的条件分布。分类分数为：

```text
score(x) = mean_over_orders[
    log P(x | y=1, synthetic, order)
    - log P(x | y=0, synthetic, order)
] + log prior
```

配置要点：

| 环节 | 配置 |
| --- | --- |
| 自监督预热 | train/test/original 特征，无标签 |
| 监督微调 | 每折独立学习两类条件密度 |
| 特征顺序 | 每 batch 随机排列 |
| 推理顺序 | 32 个顺序 |
| 交叉验证 | 6 folds |
| 单族私有分 | 一个 AO-ARM 配方六折平均达到 private `0.96258` |
| 最终模型池 | 189 个自有 stream |
| 最终混合 | L2 logistic regression，CV `0.96279`，private `0.96304` |

这个方案没有读取任何公开 OOF。最终池包含 21 个 AO-ARM stream。LR 的标准化系数中，AO-ARM 族约占 70%。作者强调该数字描述的是高相关模型池中的拟合权重。

来源：[4th place solution writeup](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/4th-place-solution-writeup)  
公开代码：[AO-ARM notebook](https://www.kaggle.com/code/olejakobrosenvold/any-order-autoregressive-transformer)

## 5. 第 5 名：CV 驱动公开栈

Abdelrahman mohsen 的方案由自有模型与公开 OOF 组成。核心信息来自提交轨迹：

| 提交阶段 | CV | Public | Private |
| --- | ---: | ---: | ---: |
| Oct 30 | 0.96231 | 0.96190 | 0.96248 |
| Oct 31 early | 0.96251 | 0.96212 | 0.96270 |
| Oct 31 morning | 0.96264 | 0.96241 | 0.96289 |
| Oct 31 afternoon | 0.96268 | 0.96240 | 0.96291 |
| Final | **0.96270** | 0.96242 | **0.96292** |

Private 分数在每次 CV 提升后同步提升。Public 在最后三次保持平盘。作者建议在公榜停滞时继续信任 CV。

来源：[5th place solution from a late joiner](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/5th-place-solution-from-a-late-joiner)

## 6. 第 7 名：GenPure 生成式 Transformer

UIT - Loc & An 的 private 分数为 `0.96263`。Public 名次 403，private 名次 7。方案由 own-only stack 与 public-assisted stack 两席组成。

### 6.1 固定验证面

所有 stream 使用：

```text
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=20261018
)
```

每份预测都校验 id、label、fold、test order、SHA-256 与 OOF AUC。标签相关特征全部在训练折内拟合。

### 6.2 GenPure

| 环节 | 配置 |
| --- | --- |
| 表结构 | 每行 21 个 column token |
| 顺序 | 每 batch 随机排列 |
| 模型 | 6 层 causal transformer，width 256，8 heads |
| 训练 | 24 或 36 epochs |
| 单 seed OOF | 最高 `0.96119` |
| 评分 | `log P(x,y=1)-log P(x,y=0)`，8 个固定顺序 log-mean-exp |
| 校准 | 每折 10% inner holdout 做 Platt scaling |
| 最终 stream | 16 个 long-trained GenPure seed |

早期 12 epoch 模型在 4/5 折选中最后 epoch，说明预算偏少。延长到 36 epoch 后，单 seed OOF 平均增加约 `0.0016`。

### 6.3 两席结构

Slot A 为 56 个自有 stream 的 L2 LR，CV `0.962287`，private `0.96259`。

Slot B：

```text
0.55 * Goodpjw245 stack
+ 0.30 * own-only stack
+ 0.15 * GenBagL
```

Slot B 的 CV `0.962473`，private `0.96263`。

最终两席只依据 CV 选择。Public 分数在版本 5 与版本 6 之间持平，private 仍随 CV 提升。作者赛前冻结替换门槛：pooled gain 至少 `+2e-5`，至少 4/5 折为正，最差折须达到或高于 `-2e-5`。

来源：[7th Place Solution — Bagged Generative Transformer + Logistic Stacking](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/7th-place-solution-generative-transformer-stacking)

## 7. 第 9 名：自监督 Transformer 与 CV-only 栈

Fritz Cremer 把每个列处理为一个 token。流程包含：

1. 全部 train/test 行做 240–2000 epoch 自监督预训练。
2. 任务包含 masked-token reconstruction 与 replaced-token detection。
3. 预训练宽度 256–1024，层数 4–8，使用 QK-norm。
4. 标签数据只做 3–4 epoch 短微调。
5. 加入 route-feature LightGBM、原始数据教师、kNN、MLP/DCN。
6. 仅使用 4 组公开 TabPFN pair。
7. 全部 stacking 权重来自 nested CV。

| 模型 | Public | Private |
| --- | ---: | ---: |
| 单个 d1024 transformer | 0.96127 | 0.96187 |
| 13 个 fine-tune transformer 混合 | 0.96167 | 0.96202 |
| CV-only 全栈 | 0.96213 | **0.96259** |

来源：[9th place solution](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/9th-place-solution-pre-trained-transformer-and-tr)

## 8. 第 11 名：Q-FT 与 300+ 模型混合

MILANFX 后期加入 Q-FT Transformer。加入 17 个 Q-FT stream 前后：

| 阶段 | OOF | Public | Private |
| --- | ---: | ---: | ---: |
| 传统模型栈 | 0.96213 | 0.96185 | 0.96235 |
| 加 Q-FT | **0.96241** | 0.96205 | **0.96254** |

最终模型池超过 300 个：XGBoost 47、LightGBM 59、CatBoost 36、RealMLP 24、Random Forest 7、Logistic Regression 5、TFM 3、Q-FT 17。最终融合器为 L2 logistic regression，`C=0.001`。

作者做了伪 public/private 切分实验。Public hill climbing 在 3 轮内开始压低模拟 private 分数。这个实验与本场真实终榜方向一致。

来源：[11th place solution](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/11th-place-solution-q-ft-made-the-difference)

## 9. 第 25 名：299 成员公开 OOF 栈

Vedant Singhal 首次参赛，private 名次 25，public 名次 299。

方案：

| 环节 | 配置 |
| --- | --- |
| 初始 pair | 531 |
| 去重与筛选后 | 299 |
| 自有模型 | 2 RealMLP、3 LightGBM、1 CatBoost |
| 社区模型 | 293 |
| 第一层 | logit 变换 |
| Stacker A | L2 LR，`C=0.003` |
| Stacker B | LightGBM，15 leaves，min 2000 rows，lr 0.03 |
| 融合 | 80% LR + 20% LGBM |

| 版本 | 成员 | OOF | Public | Private |
| --- | ---: | ---: | ---: | ---: |
| v1 | 176 | 0.962195 | 0.96182 | 0.96238 |
| v2 | 226 | 0.962210 | 0.96183 | 0.96239 |
| v3 | 299 | **0.962221** | 0.96184 | **0.96241** |

Public 最好的文件 private 只有 `0.96220`。作者最终选择 OOF 更稳的 v3。

来源：[25th Place Solution](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/25th-place-solution-a-diverse-stack-and-knowing)

## 10. 第 28 名：CatBoost 二阶栈

Tilii、Aryan、Will 的 public 名次 668，private 名次 28。

核心结构：

| 环节 | 配置 |
| --- | --- |
| 最终输入 | 470 个 logit 列 |
| 线性栈 | L1 logistic，saga，C 约 0.10–0.126 |
| 每折保留系数 | 173–192 |
| 非线性栈 | CatBoost 以 LR logit 为 baseline |
| CatBoost 调参 | Optuna 100 trials |
| CatBoost 融合 | 5 folds，5 个 test 概率向量的均值 |

| 最终文件 | CV | Public | Private |
| --- | ---: | ---: | ---: |
| CatBoost stack | 0.962249 | 0.96183 | **0.96241** |
| L1 logistic stack | 0.962241 | 0.96182 | 0.96239 |

团队发现 logit 输入优于 rank 输入。473 输入时，rank LR CV `0.9609496`，logit LR CV `0.9622097`。CatBoost 以 logistic 输出作为 init margin，只学习残差修正。

来源：[28th on Kaggle](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/28th-on-kaggle-airline-satisfaction-with-logistic)

## 11. 第 29 名：Route ID、诚实 OOF 与强正则栈

Alexdruso 的 private 分数 `0.96240`，public 名次 753。全程依据 OOF 决策。

阶段收益：

| 阶段 | OOF | Public | Private |
| --- | ---: | ---: | ---: |
| LGBM + RealMLP | 0.95917 | 0.95853 | 0.95964 |
| 加 Flight Distance route ID | 0.96093 | 0.96042 | 0.96141 |
| 加原始数据、辅助特征、12 个自有 leg | 0.96170 | 0.96126 | 0.96201 |
| 364 成员 LR 栈 | 0.96227 | 0.96184 | **0.96240** |

关键经验：

1. `flight_distance` 是 route ID。折内 TE、原数据 route rate、route count 合计带来约 `+0.0015`。
2. 原始数据行在 route 特征之后加入，带来 `+0.0002–+0.0003`。
3. RealMLP 在计分折选择 best epoch，会让 OOF 乐观约 `+0.0002`。固定最后一 epoch 可恢复诚实性。
4. 成员数从 199 增加到 364 后，最佳 L2 正则从 `C=0.1` 移到 `C=0.01`。
5. 20 个新模型族实验全部落在旧栈 `±1e-5` 内。大池 LR 会吸收“另一个好模型”。
6. 作者错过生成器路线。链式 XGBoost 条件模型 solo 只有约 `0.954`。

来源：[29th Place Solution](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/29th-place-solution-trust-your-cv-stack-hard-mi)

## 12. 第 33 名：从 Logistic Regression 建立特征体系

Liam O’Brien 上升 960 位。

两条线：

| Track | OOF | Private |
| --- | ---: | ---: |
| Own-only | 0.96190077 | 0.96213 |
| Own + external predictions | **0.96222973** | **0.96240** |

核心做法：

| 方向 | 细节 |
| --- | --- |
| 线性模型 | 先用 Logistic Regression 做特征实验 |
| RealMLP | 最强自有单族，OOF 约 `0.96141` |
| 特征 | 年龄曲线、客群交互、服务评分交互、零评分、route 统计、辅助评分预测、GPT-2 token |
| Stack | logit LR，系数可负，内层选择正则 |
| Pseudo-label | 两套 soft RealMLP student，增益有限 |
| Full-data refit | 全部 699,635 行重训，提升有限 |

来源：[33rd Place](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/33rd-place-up-960-places)

## 13. 第 55 名：Nested CV 选择 private 最佳

Hasan Cömert 的 final s21 private `0.96239`。另一个 public hedge 的 private `0.96237`。

关键结构：

| 环节 | 配置 |
| --- | --- |
| 自有模型组 | 20 |
| 公开 OOF | 247 |
| Stacker | L2 LR on logits，`C=0.001` |
| Family-wise L2 | TabPFN logits ×3，其他 TFM ×1.5 |
| 验证 | 5 个 meta fold，nested refit |
| 接受门槛 | seed 7 与 seed 1 同日均 `+1e-5`，或者 4 seeds 均值 `+8e-6` |

Nested CV 对 22 个 CV-backed 提交的 private 排序 Spearman 为 `0.996`。Public hedge 在 public 增加 `+0.00015`，private 却下降 `0.00002`。

来源：[55th place](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/55th-place-nested-cv-picked-our-private-best)

## 14. 第 10 名队伍的公开 family-wise 栈

Vivillon 队伍的独立 write-up 缺失。成员 ewtherka 的公开 kernel 给出 family regularization 机制：

| 设置 | 效果 |
| --- | --- |
| TabPFN 列 ×3 | 该族 L2 惩罚缩小 9 倍 |
| 其他 TFM 列 ×1.5 | 该族 L2 惩罚缩小 2.25 倍 |
| 0.8 LR + 0.2 LightGBM | 在 family L2 基线上持续为正 |
| clean 247 成员 | stacked-stack 删除后，nested CV `0.962211` |
| family C 0.003 | blend `0.962228` |
| family C 0.006 | blend `0.962237`，5/5 folds |

公开 kernel 的核心警示：把一个公开 245-member stack 当作单个成员再次堆叠，会产生 nested-CV 乐观。完全嵌套重建后，二阶栈收益回到零附近，较弱正则下转为负值。

来源：[L2 family-wise kernel](https://www.kaggle.com/code/ewtherka/s6e10-0-96188-lb-l2-family-wise-actually-helps)

## 15. 本队最终表现与失分复盘

### 15.1 账户内关键提交的真实 private 分数

| 提交 | Public | Private | 结论 |
| --- | ---: | ---: | --- |
| `clean247_096188.csv` | 0.96188 | **0.96237** | 账户内最佳 private |
| `r1_hedge50.csv` | 0.96214 | 0.96232 | public 中等，private 稳 |
| `r1_hedge25.csv` | 0.96206 | 0.96231 | public 偏低，private 稳 |
| `r1_hedge75.csv` | 0.96218 | 0.96228 | public 较高，private 下滑 |
| `famBag7_clean_conf.csv` | 0.96193 | 0.96226 | CV 栈型对冲有效 |
| `fam_clean_negstu_s10.csv` | 0.96193 | 0.96222 | seed bag 有效 |
| B3 `a03_negstu_t05_dis01.csv` | **0.96225** | 0.96212 | public 代表队，private 回落 |
| `a03_condstu_top40_dis01.csv` | 0.96225 | 0.96212 | 同方向回落 |
| `a03_xr_direct_a007_c009.csv` | 0.96224 | 0.96206 | 公榜微差未迁移 |
| `a03_xr_fam_direct_a007_c014.csv` | 0.96223 | 0.96205 | OOF 增量未迁移 |
| `a03_xr_fam3_direct_a004_c012_d008.csv` | 0.96223 | 0.96205 | 最强 OOF 代理仍未迁移 |

### 15.2 最大的决策错误

我们围绕 public `0.96225` 的 `a03` 方向进行了多轮微调。真实 private 显示，公榜低 3–5 个 tick 的 `clean247` 与 R1 hedge 明显更稳。

用 private 分数回看：

| 选择 | Private 分数 | Private 名次区间 |
| --- | ---: | ---: |
| `clean247` | 0.96237 | 225–389 |
| `r1_hedge50` | 0.96232 | 570–617 |
| `famBag7_clean_conf` | 0.96226 | 713–745 |
| B3 | 0.96212 | 1020–1043 |
| `clean247` 相对 B3 | **+0.00025** | 约 700 位差异 |

本队拥有更好的 private 提交，却没有把它作为终席主选。公榜排名与成百上千个同分项让我们误判了真实质量。

### 15.3 技术路线错误

| 问题 | 后果 |
| --- | --- |
| 过度围绕 public 锚点 `a03` | private 回落 |
| 把 public 微差当作模型进步 | 5e-5 以内变化受抽样方差支配 |
| OOF 池缺少独立来源审计 | 部分 OOF 与 public anchor 同源，乐观偏差高 |
| 对生成器路线投入偏晚 | 错过本场最大增量 |
| 反复优化同族弱方向 | 边际收益停在 `1e-5` 级 |
| 终席缺少明显差异化两注 | 两个席位落在同一风险方向 |

### 15.4 本队做对的部分

| 做对的部分 | 价值 |
| --- | --- |
| 保留固定 5-fold OOF | 后期仍能比较候选 |
| 建立提交回执与哈希 | 可完整追溯 |
| 使用 public OOF 池 | 快速建立 `0.9623+` 基础 |
| 建立 route、原数据教师、TFM | 基础结构正确 |
| 建立 nested CV 与 bootstrap | 能识别小样本噪声 |
| 保留 `clean247` 等低 public 候选 | 账户内已有高 private 文件 |

## 16. 公开方案的共同技术层次

### 16.1 第一层：route 与原始数据

公开方案一致确认：

| 信息源 | 典型收益 |
| --- | ---: |
| Flight Distance route ID / fold-safe TE | 约 `+0.0015` |
| route profile、count、class share | `+2e-4–+1e-3` |
| 原始数据教师 logit | `+2e-4–+4e-4` |
| 原始数据追加 | `+2e-4–+3e-4` |

这些属于本场保底层。前 100 名里，大家基本都完成这一层。

### 16.2 第二层：公开 OOF 池

公开栈常用配置：

| 方案 | 成员数 | OOF | Private |
| --- | ---: | ---: | ---: |
| Dariush clean 247 | 247 | 约 0.96221 | 0.96237 |
| Vedant v3 | 299 | 0.962221 | 0.96241 |
| Hasan s21 | 267 total | 0.962285 | 0.96239 |
| Alexdruso | 364 total | 0.96227 | 0.96240 |
| Christoffer / public stack ceiling | 约 250–400 | 约 0.9622–0.9623 | 约 0.9623–0.9624 |

公开 OOF 池把分数快速推到 `0.9623–0.9624`。这种路线的 private 上限集中在 `0.9624` 附近。

### 16.3 第三层：生成式密度分类

三个独立团队都得到同一方向：

| 方案 | 实现 | 单族/单模能力 |
| --- | --- | --- |
| Chris GPT-2 Storyteller | `P(features | label)`，30 orders，LSE | 单模 OOF `0.96242`，private 方案 `0.96318` |
| Ole AO-ARM | any-order autoregressive transformer，32 orders，LLR 平均 | 单族 private `0.96258` |
| UIT GenPure | label+features joint density，8 orders，log-mean-exp | 16 long seeds，private 栈 `0.96263` |
| Fritz transformer | masked reconstruction + RTD | transformer blend private `0.96202`，全栈 `0.96259` |

生成式模型的价值来自表示方向。它输出的误差与树模型、RealMLP、TFM 低相关。公开栈已经饱和时，这类新信息源带来的增益远高于新增普通成员。

### 16.4 第四层：正则化与融合

公开方案反复验证：

| 技术 | 结论 |
| --- | --- |
| logit + L2 LR | 本场主流，稳定 |
| L1 LR | 470 列时保留约 180 列，private 有效 |
| CatBoost init margin | 以 LR 为 baseline 学残差，private 28 名 |
| family-wise L2 | TFM 族降低惩罚，多个 fold seed 为正 |
| 80% LR + 20% LGBM | 稳定小增益 |
| 负系数 | 允许抵消高相关共同噪声 |
| rank 融合 | 适合差异较大的文件 |
| stacked-stack | nested CV 乐观风险高 |

## 17. 与生成器相关的数据取证模板

下一场 Playground 应在第一天执行：

1. 检查数值 tokenizer。记录 3 位、4 位数字的 token 数量与前缀结构。
2. 对原始数据训练 GPT-2 或 GReaT 类前向模型。
3. 估计逐列采样温度。用原始分布与合成分布做 KL 校准。
4. 检查标签位置。比较 target-first、target-last、target-anywhere。
5. 检查 top-k 与 temperature 能否复现边际分布。
6. 若生成器指纹成立，立即训练 target-first density classifier。
7. 密度模型使用 original/unlabeled rows 做预热。
8. 注意特征顺序随机化。推理阶段使用 30–32 个顺序。
9. 保存每个 seed 的 OOF/test pair，后续作为独立 family 入栈。

## 18. 下一场执行顺序

### Day 1

| 顺序 | 任务 | 验收 |
| ---: | --- | --- |
| 1 | 固定 folds 与提交格式 | 所有 stream 同一 fold hash |
| 2 | route/原始数据 base | 相对 raw GBDT 有稳定增益 |
| 3 | tokenizer/采样取证 | 有可复现指纹 |
| 4 | target-first 小模型 | 单模达到强 GBDT 附近 |

### Day 2–4

| 顺序 | 任务 | 验收 |
| ---: | --- | --- |
| 5 | 扩展生成式 seed | 单族 OOF 持续上升 |
| 6 | 加 TFM/RealMLP/GBDT | 家族方向与生成式低相关 |
| 7 | nested LR/L1/CatBoost stack | 2 个 fold seed 同向 |
| 8 | 保存 OOF/test pair | 哈希、长度、fold 全套校验 |

### Day 5 以后

| 顺序 | 任务 | 验收 |
| ---: | --- | --- |
| 9 | 冻结接受门槛 | 先写门槛，再看结果 |
| 10 | 建两注组合 | 一注 CV 最强，一注明显正交 |
| 11 | public 只做校准 | 差值至少 2 倍 public 噪声 |
| 12 | 终席手选 | 选择依据为 private 期望 |

## 19. 建议的终席规则

终席组合应采用“CV 主注 + 正交对冲注”：

| 席位 | 选择标准 |
| --- | --- |
| A | nested CV 最高，private gap 历史稳定 |
| B | 与 A 的 rank rho `<0.995`，且自身 CV 距 A 小于 `0.0002` |

本场两份优秀对冲组合：

| 组合 | Rho | Private |
| --- | ---: | ---: |
| clean247 + R1 hedge50 | 约 0.996 | 0.96237 / 0.96232 |
| UIT slot A + slot B | 0.98 左右 | 0.96259 / 0.96263 |
| Chris public stack + high-CV stack | 高相关，分工明确 | 0.96262 / 0.96260 public，终胜 private 0.96318 |

终席选择必须以 nested CV、独立来源、私榜方差为主。公榜 1 tick 差异缺少决策价值。

## 20. 证据质量与缺口

| 证据 | 等级 | 说明 |
| --- | --- | --- |
| 最终 leaderboard private 表 | 官方 | 本文榜单数据源 |
| 公开 write-up 中作者自述的 CV/public | 原文数字 | 多数无法逐行复算 |
| 公开 kernel 的 family L2 实验 | 原文数字 + 代码 | 有完整实现与 fold 结果 |
| GPT-2 target-first 单模 OOF | 原文数字 | 作者给出配方与工作示例 |
| 本队账户 final private | 官方 | 49 个 completed submission 已显示 privateScore |

公开方案缺口：

| 队伍 | 缺口 |
| --- | --- |
| Prior | 独立 write-up 缺失 |
| Christoffer Thimsen | 独立 write-up 缺失 |
| srikalyan | 独立 write-up 缺失 |
| Maher el Ouahabi | S6E10 公开方案缺失 |
| Vivillon | 独立 write-up 缺失，成员 kernel 可作部分证据 |

## 21. 最终学习清单

1. **先识别生成器，再堆模型。** 本场最大增益来自生成机制建模。
2. **CV 必须保护 private 决策。** 公开 stack 的 public 名次与 private 名次经常相反。
3. **OOF 来源需要审计。** 同折、stack-of-stacks、fold 内 early stopping 都会抬高读数。
4. **栈增长后重新调正则。** 成员数从 200 到 400，最佳 C 会移动一个数量级。
5. **新信息优先于新 seed。** 同族 seed 只降低方差，难改 private 排名。
6. **保留低 public、高 CV 的文件。** 本队 `clean247` 就是最直接的证据。
7. **两席位需要两个风险方向。** 两份 rho `0.999+` 的文件属于同一注。
8. **public 微差必须做噪声尺。** 约 `sd ≈ 0.003 × rank_diff_std` 可作为操作尺。
9. **Transformer 全面覆盖四类路线。** TFM、Q-FT、target-last、target-first 都值得建。
10. **记录每次决策的理由。** 赛后复盘能区分“模型失败”与“选择失败”。

## 22. 本队下一步工程改造

| 改造 | 目标 |
| --- | --- |
| 新增 generator forensic notebook | 首日判断 target-first 是否值得投入 |
| 新增 target-first GPT pipeline | 2 epoch smoke，能在单卡完成 |
| 新增 density-family OOF 标准 | 与树模型同折、同 id、同 test order |
| 新增 OOF provenance manifest | source、fold、early-stop、hash 全记录 |
| 新增 public-noise calculator | 自动计算两份提交的 public 方差 |
| 新增 terminal-seat optimizer | 以 CV、rho、private variance 选两席 |
| 新增 post-deadline score collector | 自动拉取所有提交的 private score |

## 23. 可复现数据

本地文件：

- [final_private_leaderboard.csv](/root/autodl-tmp/s6e10/docs/final_private_leaderboard.csv)
- [leaderboard_public_private_merged.csv](/root/autodl-tmp/s6e10/docs/leaderboard_public_private_merged.csv)
- [writeups_s6e10_final](/root/autodl-tmp/s6e10/docs/writeups_s6e10_final)

主要公开来源：

- [Chris Deotte, 1st](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/1st-place-tfms-and-llms-with-tabular-data)
- [Ole-Jakob, 4th](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/4th-place-solution-writeup)
- [Abdelrahman mohsen, 5th](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/5th-place-solution-from-a-late-joiner)
- [UIT - Loc & An, 7th](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/7th-place-solution-generative-transformer-stacking)
- [Fritz Cremer, 9th](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/9th-place-solution-pre-trained-transformer-and-tr)
- [MILANFX, 11th](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/11th-place-solution-q-ft-made-the-difference)
- [Vedant Singhal, 25th](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/25th-place-solution-a-diverse-stack-and-knowing)
- [Tilii - Aryan - Will, 28th](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/28th-on-kaggle-airline-satisfaction-with-logistic)
- [Alexdruso, 29th](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/29th-place-solution-trust-your-cv-stack-hard-mi)
- [Liam O’Brien, 33rd](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/33rd-place-up-960-places)
- [Hasan Cömert, 55th](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/55th-place-nested-cv-picked-our-private-best)
- [AO-ARM public notebook](https://www.kaggle.com/code/olejakobrosenvold/any-order-autoregressive-transformer)
- [Family-wise L2 public kernel](https://www.kaggle.com/code/ewtherka/s6e10-0-96188-lb-l2-family-wise-actually-helps)
- [Philipp Singer TabPFN starter](https://www.kaggle.com/code/philippsinger/tabpfn-3-starter-playground-series-s6e7)
