# 收官提交清单（Final Submissions）

> 规则：本场每天最多 10 发；**最多可挑 2 份 Final Submission 计私榜**（`kaggle competitions pages --page-name rules` 原文）。
> 截至 2026-10-13 01:50 CST，我们公榜最好 **0.96190（#6）**；榜首 0.96243 / #2 0.96217 / #3 0.96200 / #4 0.96193 / #5 0.96191。

## 一、候选（按"推荐度 + 互补性"）

| 优先级 | 文件 | 公榜 | 组成 | md5 |
| --- | --- | --- | --- | --- |
| **① 主** | `submissions/mix_dual12b.csv` | **0.96190** | 0.75×`d25_poolNN25` + 0.125×ctx + 0.125×汤 | `bc73d0100f881d7473e44dcff0938184` |
| **② 对冲** | `submissions/mix_ctx25_dv25.csv` | **0.96190** | 0.75×`mix_ctx25` + 0.25×派生超家族 | `31d28ed4a5014f3d1120bbd6112b8956` |
| 备 | `submissions/mix_ctx25.csv` | 0.96190 | 0.75×锚 + 0.25×ctx（首个有效注入） | `2d763a6fd07a26eb5775cd7915ae3d6b` |
| 备 | `submissions/mix_s31_25.csv` | 0.96190 | 0.75×锚 + 0.25×s31 | `bfec7d0975407415fceeb124569849ae` |
| 备 | `submissions/mix_pC25.csv` | 0.96190 | 0.75×锚 + 0.25×共识伪标 | `cccdb98ac3c574af2ab043434372f769` |
| 备 | `submissions/mix_cons3.csv` | 0.96190 | 三个 0.96190 的共识 | `93829b902cb975a1446d0d4f7984f76f` |

> ①② 是这 8 个 0.96190 候选里**彼此最不相似**的一对（ρ = 0.999837，其余组合 ≥0.99986）。

## 二、冻结前动作（比赛最后 48 小时）

1. `md5sum submissions/<候选>.csv` 与上表核对；
2. `python src/guard_submission.py --submission submissions/<候选>.csv --sample input/sample_submission.csv` → PASS；
3. 重新生成一次（可选，验证可复现）：
   - ① `python src/mixN.py --names d25_poolNN25 poolNN_ctx100_realm_rankAUC_pseudo_f777 famBag6 --weights 0.75 0.125 0.125 --out mix_dual12b_v2`（应与 ① 逐位一致）；
4. 在 Kaggle 网页 **Competitions → S6E10 → My Submissions** 勾选这 2 份为 Final Submissions（CLI 无法选择，需要手动点选）；
5. 把选择理由与被弃候选写入 `EXPERIMENTS.md`。

## 三、注

- 公榜微差（±1.5e-5）在统计上不可判读（我们 8 个候选并列 0.96190，而实测与 OOF 完全脱钩）；
- 唯一有正向证据的机制是"旧锚点 + ≤25% 单/双家族注入"，①② 都属于该族；
- #1（0.96243）与 #2（0.96217）领先公开生态 3e-4~5e-4，方法未公开，且公开池已收敛在 0.96184–0.96187（在我们之下）→ 私榜存在"公榜拟合回落"的可能，我们的诚实解在私榜有相对优势。


## 四、可复现性验收（02:35 CST）

| 候选 | 组成部分（`logs/<name>.json` 记录） | 重算 vs 产物 |
| --- | --- | --- |
| `mix_dual12b` | 0.75×`d25_poolNN25` + 0.125×`poolNN_ctx100_realm_rankAUC_pseudo_f777` + 0.125×`famBag4` | Spearman **1.00000000**，**排序逐位一致** ✔ |
| `mix_ctx25_dv25` | 0.75×`mix_ctx25` + 0.25×`poolNN_dv_top100_realm_rankAUC_pseudo` | Spearman **1.00000000**，**排序逐位一致** ✔ |

→ 冻结协议要求的"重跑 == 候选"对两席**均已满足**。

## 五、基座战役现状（02:35 CST）

`ptk_rl_v3`（RealMLP-TD，教师=mix_ctx25，3 seed）：fold 0-1 = 0.961706 / 0.960636；
`ptk_rl_v4`（8 epoch，教师=famBag6）：fold 0-2 = 0.961698 / 0.960591 / **0.962134**；
`ptk_ftt_v1`（FT-Transformer）：fold 3（≈0.9604）。
→ 全部停留在"成员量级"（0.9606–0.9617），**达不到 0.9625 的家族门槛**，对公榜份额无望（与 `mix_ptk25` = 0.96176 的实验一致）。


## 六、`hedge3` 实测（02:50 CST，ref 57115272）= **0.96190**

跨三族对冲（0.5×`mix_dual12b` + 0.25×`famBag6` + 0.25×`anchor3_ctx25`）拿到 **0.96190**，
与两族/单族候选同分 → 这是第 **10** 个 0.96190 候选。

**结论**：只要候选里含 ≥50% 的"LB 已验证锚点族"，公榜就回到 0.96190（汤/新锚点单独都更差，但被锚点族"拉回"）。

**双席最终建议（更新）**：

| 席位 | 候选 | 公榜 | OOF | 理由 |
| --- | --- | --- | --- | --- |
| ① | `mix_dual12b` | 0.96190 | 0.9627033 | 最干净的已验证配方（锚点 + 12.5%ctx + 12.5%汤）|
| ② | **`hedge3`** | **0.96190** | **0.9628433** | **跨三族、OOF 更高、与① ρ=0.99979**（互为最分散的 0.96190 组合）|

备选②：`mix_ctx25_dv25`（0.96190，OOF 0.9627666，与① ρ=0.999837）。


## 七、`hedge4`（famBag7 版）验收 —— 与 `hedge3` 等价

用最强汤 `famBag7` 替换 `hedge3` 里的 `famBag6`：

| 候选 | OOF | md5 | 与 `hedge3` 的 ρ |
| --- | --- | --- | --- |
| `hedge3`（famBag6） | 0.9628433 | `2df9cf0cb5839e8f596fcdb2b1282ab6` | — |
| `hedge4`（famBag7） | 0.9628436 | `08700728e02f3a7f633d8057e1e2edbf` | **0.999999** |

→ 两代汤已收敛（famBag7 仅 +2.7e-6 文件级 OOF），**hedge4 与 hedge3 实质同一份文件** → **无需替换、无需再花额度**。
**最终双席维持：`mix_dual12b` + `hedge3`。**

## 八、全部后台任务已收尾（03:20 CST）

GPU 空闲（0%），无残留进程；`famBag7`（池 124 家族）为最终一代汤；`ptk_ftt_v1`（FTT，0.959798）等全部成员已入库/记录。


## 九、若还有 1 发额度：首选 `famBag7_mix25`（03:20 CST 备好）

| 项 | 值 |
| --- | --- |
| 候选 | `submissions/famBag7_mix25.csv`（0.75×`d25_poolNN25` + 0.25×`famBag7`） |
| OOF | 0.9627000 |
| 预期 | **0.96190**（唯一已验证配方 × 史上最强结构） |
| md5 | `2698387b3529d75d7a40be8526f19f1a`（guard PASS，03:20 复核） |
| 价值 | 完成"汤第 4 代是否仍停 0.96190"的最后一测；若意外 >0.96190，则混合层仍有残余空间 |

备选：`famBag7_mix50`（OOF 0.9628037，OOF 更高但 famBag6 版公榜仅 0.96189）。
