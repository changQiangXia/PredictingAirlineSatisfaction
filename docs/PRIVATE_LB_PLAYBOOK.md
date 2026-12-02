# 私榜优先：公私榜选择手册（S6E10 专用）

> 来源：kaggle-score-climb / agentic-kaggle-skill / nvidia-kaggle-skill 的收官规则，
> 叠加本场实测数据（公榜 20% ≈ 60k 行、私榜 80% ≈ 240k 行、OOF 700k 行）。

## 一、Skill 里的硬规则（按原文件）

| 来源 | 规则 |
| --- | --- |
| `references/top-rules.md` #1–15 | CV 与 LB 不同向时先修验证；LB 是随机变量不是目标函数；分带极窄时 LB 微差无信息；前 11 名有 7 队只交 1–2 次 |
| `references/submission-portfolio.md` | 风险分层：至少 1 个"保守候选"（少后处理/低 public 依赖）；选提交按 OOF 不按 LB；收官 48h 只做复现/选择/格式 |
| `assets/endgame_checklist.md` | T-24h 先提保守候选再提 CV 最强；保留 1 次提交余量；不因 public 微差临时改选择 |
| `references/idea-playbook.md` S2/S3 | LB 扎堆 → 停止 LB 调参；shakeup 场次 CV 与私榜相关高于公榜 |
| `references/validation-to-lb.md` | LB 只占 10% 时以 CV 选模；CV-LB 相关性未建立前，LB 提升先当噪声 |
| `references/case-books/tabular.md` | 多场 Playground：公开榜涨、私榜跌（WBF +0.003 → 私榜 −0.001）；私榜更贴近 CV |

## 二、公开区新增的量化工具（本轮新增）

- **噪声公式**：`sd(public gap) ≈ 0.0012·√(1−ρ)`（korokke3 #750480，136 对实测）；
  私榜切片 4× → 噪声约减半。
- **配对 DeLong**（locdunhat 评论）：直接算两模型 AUC 差的方差，比秩相关公式准
  （实测公式低估 20–45%），实现于 `src/delong_pair.py`。
- **反转率**：public/private 排名反转在 z∈[1.5,2] 时 15%，z≥3 时 0.7%。
- **禁止校准**：isotonic 掉 ~1e-4、15 箱直方图掉 1.6e-3（#750878）；只用 logit/秩。
- **栈级 OOF 不能当成员**（goodpjw2008 警告）：会让 nested CV 虚高 +4e-5 而测试不变。

## 三、本场实测的关键数字

| 候选 | CV (OOF) | 公榜 | CV-LB 落差 | 判定 |
| --- | --- | --- | --- | --- |
| 我们锚点 `mix_s31_25` | 0.962700 | 0.96193 | 7.7e-4 | CV 虚高，但公榜已验证 |
| 我们的 16 成员 LR 栈 | 0.962549 | — | — | 与锚点高度相关 |
| 非线性 meta gate | 0.962666 | **0.96175** | 9.2e-4 | 不可迁移，弃 |
| 对方 181 CV 栈 | 0.962166 | **0.96178** | 3.9e-4 | 公榜低于锚点，弃 |
| `mix_cx12_rf08` | —（测试侧混合） | 0.96193 | — | 锚点族代表 |
| `priv_hedge73`（0.7 rf08 + 0.3 TabPFN-summit） | — | **0.96203** | — | 中间态对冲 |
| `tabpfn_summit10_exact`（0.9 summit + 0.1 TabPFN） | — | **0.96213** | — | 公榜最强（rank 8） |
| summit_c1 / c2 | — | 0.96210 | — | 纯公榜表面 |

**秩相关**：rf08 vs summit 0.9953；priv_hedge73 vs tabpfn_summit10 0.9980；
rf08 vs own_cv181 0.9984。

## 四、终局两席决策（私榜优先）

Kaggle 参数：`numScoredSubmissions = 2`，默认自动选公榜最高的两发。
**必须在截止前手动改选**，否则会全押 summit 家族（纯公榜过拟合）。

| 席位 | 候选 | 理由 |
| --- | --- | --- |
| **私榜席** | `priv_hedge73`（0.96203）或 `mix_cx12_rf08`（0.96193） | 70–100% 自有 CV 结构；公榜已实测不塌 |
| **公榜席** | `tabpfn_summit10_exact`（0.96213） | 实测 rank 8；TabPFN 10% 注入有真实低秩相关增益 |

**不选**：纯 summit（无 OOF）、meta_gate、181 CV 栈、任何校准/分箱产物。

## 五、截止前检查清单

- [ ] 手动把两席改为：`tabpfn_summit10_exact` + `priv_hedge73`（或 rf08）
- [ ] 确认两发 ρ < 0.999（当前 0.9980，满足）
- [ ] 两发都过 `guard_submission.py`（已 PASS）
- [ ] 复核 md5：tabpfn_summit10_exact `6dff59dbc18025bf28e308118008aa7d`，priv_hedge73 `b0e563194a4c34f685ca53c2fa19b501`
- [ ] 保留 ≥1 次提交余量到截止前
- [ ] 不再因公榜 1e-5 微差改动选择

## 六、Skill 案例里的 Playground 特有规律

| 场次 | 事实 | 迁移到本场 |
| --- | --- | --- |
| **s3e9** | CV 5407 行 vs 公榜 721 行；冠军靠 CV + 多样性；只交 ≤2 次 | 本场公榜 60k / 私榜 240k / OOF 700k → **CV 是最强测量仪** |
| **s3e22** | 7 区域 shakeup：公榜高私榜崩；前 11 名有 7 队只交 1–2 次 | 本场 summit 家族正是"公榜高"形态 → 必须配一个 CV 保守席 |
| **s3e25 / s3e14** | 指标有结构（中位数/档位）时后处理能大赚 | AUC 无此结构（单调不变），**校准/分箱只会掉分** |
| **s3e8** | 秩平均/线性融合有效；复杂元模型易失效 | 我们的 LR 栈/LGBM meta 实测同结论（meta 公榜 0.96175） |
| **tabular 案例书** | "公开榜不可信，私榜更贴近 CV"（3rd/4th/7th 一致） | 私榜席以 CV 证据为主 |

## 七、终局两席决策树（可直接执行）

1. 候选必须有 **OOF** 才能进"CV 席"；无 OOF 的（summit/TabPFN-summit）只能进"公榜席"。
2. CV 席 = nested OOF 最高者；用 `src/delong_pair.py` 与次优者比较，z<2 视为同级，优先选**结构更独立**的。
3. 公榜席 = 公榜最高且**与 CV 席 ρ<0.999** 的候选；若 ρ≥0.999，说明是同一发，换一个家族。
4. 两席都过 `guard_submission.py`，记录 md5 与提交 ref。
5. 截止前手动改选，保留 ≥1 发余量。

**当前推荐**：

- CV 席：`priv_hedge73`（0.96203，70% 自有）或 `mix_cx12_rf08`（0.96193，纯自有）；
- 公榜席：`tabpfn_summit10_exact`（0.96213）；
- 二者 ρ=0.9980（<0.999 ✅）。
