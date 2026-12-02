# 收官候选组合（2026-10-05 收工版）

> **当前主提交 = `candidate_AUXPS138.csv`**（nested CV **0.962180**，公榜 **0.96175**，并列第 2–3 名，ref 56850966）
> 构成：114 自训/公开成员 + sachith7 公开 22 成员库 + 一代栈教师蒸馏 RealMLP + **aux_ev×蒸馏合体 RealMLP**
> 复现凭证：`logs/stacklr_candidate_AUXPS138.json`（138 成员名单+权重）、`submissions/final_candidate_table.csv`（SHA256）
> 交接单：`docs/NEXT_SESSION.md`

> 规则（预注册）：最终提交 = **只用冻结成员池**、在**通过 5/5 折 + ≥2SE 采纳检验**的版本里选 nested CV 最高者；
> 若没有任何新增成员通过检验，则提交**锚候选**（114 成员 LR 栈，C=0.03）。
> 公榜只做 sanity check，不作为选择依据（本项目 13 次提交证明 CV 可信、LB 噪声为主）。

## 候选表（同一评测面）

| 候选 | nested CV | 5 折 SE | 与锚的秩相关 | 采纳检验 | 说明 |
| --- | --- | --- | --- | --- | --- |
| **candidate_CH137**（当前最强） | **0.962127** | ±0.000017 | — | **ADOPT（+1.12e-4，5/5 折，6.73 SE）** | 114 + 22 公开成员 + 栈教师蒸馏 RealMLP |
| candidate_PS115 | 0.962095 | ±0.000014 | — | **ADOPT（+8.0e-5，5/5 折）** | 114 + 栈教师蒸馏 RealMLP |
| candidate_CH136 | 0.962042 | ±0.000006 | — | **ADOPT（+2.7e-5，5/5 折）** | 114 + 22 公开成员（sachith7 库） |
| **candidate_TABPFN114**（锚） | **0.962015** | ±0.000233 | 1.00000 | —（基准） | 114 成员全池 LR 栈；格式体检 PASS |
| candidate_TPF_tpf5_catfd10 | 0.962018 | ±0.000233 | 0.99996 | **REJECT**（2/5 折，+2e-6，0.28SE） | 加入我们自训全上下文 TabPFN |
| candidate_PLUS120 | 0.962013 | — | 0.99991 | REJECT | 精选 6 个"强×新"成员 |
| candidate_LT115 | 0.962011 | ±0.000231 | — | REJECT（2/5 折，−4e-6） | 加入 linear_tree LGBM |
| candidate_SWAP_catfd10 | 0.962010 | ±0.000236 | — | REJECT（2/5 折，−5e-6） | 替换同族最弱者 |
| candidate_TABPFN113（已交） | 0.962010 | — | 0.99995 | — | 公榜 0.96170（rank 1） |
| candidate_RAW115 | 0.962008 | — | 0.99997 | REJECT | 加入 raw-only LGBM |
| candidate_RANK114 | 0.960997 | — | — | REJECT（−0.001） | rank 空间融合 |

全部候选的 SHA256 前缀见 `submissions/candidate_table_2026-10-05.csv`。

## 结论

1. **主提交 = `candidate_TABPFN114.csv`**（与 `anchor114.csv` 逐位一致：Spearman 1.000000、最大差 0.0）。
   理由：它是唯一"零未验证增量"的候选；所有试图加入新成员的版本都没通过 5/5 折条件。
2. **信息性对照（可选，需用户批准）= `candidate_TPF_tpf5_catfd10.csv`**：CV 最高（+2e-6）、但与主候选相关 0.99996——
   它不是真正的对冲，只用于确认"加入未采纳成员后公榜是否变化"，预计差值落在噪声里（±0.0003）。
3. **不要**因为公榜微差临时改选择（S6E2 冠军教训 + 我们的噪声实测：public sd≈0.00063、private sd≈0.00034）。

## 风险与保护

- 训练/测试无漂移（对抗 AUC 0.5019）→ CV 与私榜同分布，CV 选择稳。
- 私榜 21 万行、噪声 sd≈0.00034；我们内部候选差距 ≈1e-5 → 名次由抽样噪声主导。
- 提交前体检：`guard_submission.py` PASS（行数/ID 顺序/取值域全过）。
- 成员冻结纪律：所有参与主候选的成员文件已冻结（一旦提交使用不再改写）。
