# 终局提交席位记录（Kaggle numScoredSubmissions = 2）

> Kaggle 公开 API 不暴露"被选中"标记（submissions/list 只有 ref / fileName / publicScore /
> privateScore / status / date；内部方法全部 404）。以下信息来自用户记忆 + 代表队替换历史。

## 今日之前（截至 2026-10-22 之前）

| 席位 | 文件 | ref | 公榜 | 本地文件 | md5 |
| --- | --- | --- | --- | --- | --- |
| **系统选中（用户确认）** | **mix_cx12_rf08.csv** | **57295609** | 0.96193 | submissions/mix_cx12_rf08.csv（guard PASS） | fc3283032e4859a2a52b0602a5057d25 |
| 第二席（据替换序列推断） | mix_cx12_s08.csv | 57287887 | 0.96193 | submissions/mix_cx12_s08.csv | 45c2bbab3cedfe766acdfb5ba6337fe3 |

代表队替换序列（logs/lb_watch.csv + docs/HANDOFF_2026_10_17.md）：

1. 57274868 mix_fnd35（10-16 16:27）
2. 57278236 mix_fnd35_cx12（10-16 17:58）
3. 57287887 mix_cx12_s08（10-17 00:07）
4. 57295609 mix_cx12_rf08（10-17 交接文档）

排序：rf08 > s08 > cx12 > fnd35 …（同显示 0.96193，靠六位小数/代表队替换读出）。

## 当前（2026-10-23 之后）

公榜最高的两发已变为 summit_c1 与 summit_c2（均 0.96210，ref 57535577 / 57535620）。
若依赖系统自动选择，终局两席会全押公开 summit 家族（纯公榜表面调优，作者自警私榜风险）。

收官建议：截止前手动选两席 —— 一席 summit_c1（保公榜），一席 CV 支撑候选
（mix_cx12_rf08 或锚点/priv_cv2），避免 200 名级别的私榜回撤。
