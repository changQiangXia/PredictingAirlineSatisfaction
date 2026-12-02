# S6E10 终局两席（持久化记录）

**更新时间**：2026-10-22 20:05 UTC（北京 10-23 04:05）
**团队**：CHEN Xiang（teamId 17024637）
**比赛参数**：`numScoredSubmissions = 2`
**策略**：私榜优先（private-first）
**机器可读配置**：`configs/final_selection.json`

## 两席

| 席位 | 文件 | ref | 公榜 | md5 |
| --- | --- | --- | --- | --- |
| **公榜席** | `probe_dose15.csv` | **57536286** | **0.96213** | `716c75519840871242254ec4140914a4` |
| **私榜席** | `priv_hedge73.csv` | **57536184** | **0.96203** | `b0e563194a4c34f685ca53c2fa19b501` |

两席秩相关 **ρ = 0.998099**（<0.999，满足"两席必须不同"）。

- 公榜席组成：`0.85 × nina 0.96210 + 0.15 × mehran TabPFN`（TabPFN 与 summit ρ≈0.9961，低相关注入）。
- 私榜席组成：`0.70 × mix_cx12_rf08（我们自有 CV 栈）+ 0.30 × 公榜席`。

## 备选私榜席

`mix_cx12_rf08.csv`（ref **57295609**，公榜 0.96193，md5 `fc3283032e4859a2a52b0602a5057d25`）：
纯自有 CV 结构，对公开表面零暴露；若想完全规避公榜过拟合风险，用它替换 `priv_hedge73`。

## 备选公榜席

`tabpfn_summit10_exact.csv`（ref **57536114**，公榜 0.96213，md5 `6dff59dbc18025bf28e308118008aa7d`）：
10% TabPFN 剂量，显示分相同；若想保留已提交更久、更"成熟"的 ref 可选用它。

## 四发探针结果（2026-10-22）

| 探针 | 组成 | 公榜 | 结论 |
| --- | --- | --- | --- |
| `probe_dose05` | 0.95 summit + 0.05 TabPFN | 0.96212 | 5% 剂量略低 |
| **`probe_dose15`** | **0.85 summit + 0.15 TabPFN** | **0.96213** | **胜出，成为代表队** |
| `probe_ab10` | 0.90 summit + 0.10 **我们 ab_pfn_catfd10** | 0.96207 | 注入物换成更强的自家 TabPFN 反而更差 → 与 summit 相关性更高 |
| `probe_cv10` | 0.90 summit + 0.10 own_cv181 | 0.96209 | CV 栈注入不如 TabPFN |

**剂量曲线**：5% → 0.96212，10% → 0.96213，15% → 0.96213（10–15% 为平台）。

## 已排除

| 候选 | 公榜 | 排除理由 |
| --- | --- | --- |
| `meta_gate_v1` | 0.96175 | 非线性元门控：nested OOF 0.962666 但公榜 0.96175（CV-LB 脱嵌） |
| `own_cv_stack_181` | 0.96178 | 低于自有锚点；skill `oof_report.py` 配对 bootstrap 确认其 OOF 显著更差（−4.5e-4，95%CI [−6.8e-4, −2.5e-4]） |
| `summit_c1` / `summit_c2` | 0.96210 | 纯公榜表面调优、无 OOF，仅作后备 |

## 截止前必做（手动）

1. Kaggle → 该比赛 → **My Submissions** → 手动勾选两席：
   - 公榜席 ref **57536114**（`tabpfn_summit10_exact`）
   - 私榜席 ref **57536184**（`priv_hedge73`）
2. 确认页面显示两席已选中（黄色标记），**不要依赖自动选择**——默认自动会选公榜最高的两发（summit_c1 + summit_c2）。
3. 复核 md5 与 guard（运行 `src/check_final_selection.py`）。
4. 保留至少 1 次提交余量直到截止。

## 依据（摘要）

- kaggle-score-climb：LB 是随机变量、按 OOF 选提交、两席需不同、至少一个保守候选；Playground 案例 s3e9/s3e22 显示私榜更贴 CV。
- 公开区量化：`sd ≈ 0.0012√(1−ρ)`；私榜切片 4×、噪声减半；配对 DeLong（`src/delong_pair.py`）。
- 实测：181 栈公榜 0.96178、meta gate 0.96175，均被证伪。
