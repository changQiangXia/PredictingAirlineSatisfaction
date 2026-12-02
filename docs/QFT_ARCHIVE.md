# Q-FT 归档（Qwen3-0.6B + LoRA 读表格行）— 2026-10-17 09:31 暂停

> 状态：**已停止训练，GPU 已释放**。所有产物与配方留档，随时可按下面命令续训（脚本自带断点续跑：已有 `oof/<name>_f<k>_oof.csv` + `preds/<name>_f<k>_test.npy` 的折会跳过）。

## 1. 这是什么

按公开区 #750009《How to build a Tabular Transformer!》(cdeotte) 复现并扩展的家族：
把每行的 21 个特征各自变成一个 token（列嵌入用 Qwen 词向量初始化 + 取值嵌入 + 周期数值嵌入，RMSNorm 对齐到 Qwen 嵌入尺度），
22 个 token（21 特征 + CLS）直接以 `inputs_embeds` 送入 **Qwen3-0.6B**，冻结骨干、用 **LoRA** 适配，读 CLS 位置做二分类。

代码：`src/qft_s6e10.py`（自研实现，含所有开关）；模型缓存：`cache/hf/hub/models--Qwen--Qwen3-0.6B`（1.5GB）。
环境：`transformers==4.56.2`、`peft==0.17.1`、`accelerate==1.10.1`、`torch 2.5.1+cu121`（transformers 5.x 要求 torch≥2.6，已避开）。
离线运行必须带 `HF_HUB_OFFLINE=1 HF_HOME=$PWD/cache/hf`（否则会卡在联网校验）。

## 2. 已完成实验与数字（全部折 0，同一共享 5 折）

**trick 筛选（10 万行 / 1 epoch）**

| 变体 | 配置 | val AUC |
| --- | --- | --- |
| A | 因果注意力 + 线性头 | 0.954050 |
| B | **双向注意力** + 线性头 | **0.954632 (+5.8e-4)** |
| E | B + **掩码特征辅助任务**（aux 0.3/w 0.3） | **0.954828 (+2.0e-4)** ← 最佳 |
| C2 | 双向 + MLP 头 + cls+mean 读出 | 0.954466 |
| D | 双向 + verbalizer（Yes/No LM head） | 0.954419 |
| F | 双向 + EMA + token dropout + 学习列位置 + 列置换 TTA | 0.949126（token dropout 破坏归一化尺度） |

**容量探针（20 万行 / 1 epoch，同一验证集）**

| 配置 | 可训练参数 | val AUC |
| --- | --- | --- |
| **qkv r16（= 最终采用）** | 3.2M | **0.955982** |
| all-linear r16（= cdeotte 的 10.1M 档） | 10.09M | 0.955414 |
| all-linear r32 + rsLoRA | 20.19M | 0.955714 |

→ **加大参数量不涨反跌**，容量不是瓶颈。

**全量跑（560k 行 / 3 epoch，配置 A + aux + 双向；每次 33.4 分钟、峰值 12.5GB）**

| 折 | val AUC | 同折我方 TabPFN 成员 | 差距 |
| --- | --- | --- | --- |
| 0 | 0.958397 | 0.961897 | −3.5e-3 |
| 1 | 0.957508 | 0.960857 | −3.3e-3 |

**相关性/可用性**

- ρ(Q-FT, 锚点) = **0.939**（池内最低，之前纪录 0.975）；
- 直接注入任何剂量都稀释（1% → −7e-6，5% → −4.7e-5，30% → −6e-4）；
- 因此**不能作为候选注入物**；唯一未被检验的价值是"进大栈取正交信息"。

**判定**：参考配方（cdeotte 公开值 0.959795）也仍比我们池内最强成员低 ~1.8e-3，离注入门槛（≈0.96190 等价）差得远。
这条线**暂停**；若续训，先补齐 5 折 → 跑栈集成检验，只有栈检验为正才值得继续投入。

## 3. 产物清单

| 路径 | 内容 |
| --- | --- |
| `src/qft_s6e10.py` | 实现（含 LoRA/注意力/读出/头/正则/自监督/伪标签/TTA 全部开关） |
| `oof/qft_aux_full_f{0,1}_oof.csv` | 已完成两折的 OOF 预测（含 id/satisfaction） |
| `preds/qft_aux_full_f{0,1}_test.npy` | 已完成两折的测试预测 |
| `logs/qftA_base.log` … `logs/qftF_ema_drop.log` | trick 筛选原始日志 |
| `logs/cap{A,B,C}_*.log` | 容量探针日志 |
| `logs/qft_aux_full{,2}.log` | 全量两次运行日志（第一次折 0 后被主动替换，第二次续跑折 1） |
| `cache/hf/` | Qwen3-0.6B 权重 + tokenizer（1.5GB，删了要重下 156 秒） |

## 4. 续训命令（随时可用）

```bash
cd /root/autodl-tmp/s6e10
PY=/root/miniconda3/envs/kaggle/bin/python
export HF_HOME=$PWD/cache/hf HF_HUB_OFFLINE=1
# 续跑缺失折（折 0/1 会自动跳过）
$PY src/qft_s6e10.py --name qft_aux_full --fold-list 0 1 2 3 4 --epochs 3 --batch 256 \
  --grad-ckpt 0 --attn-mode bidir --head linear --readout last \
  --aux-mask 0.3 --aux-weight 0.3 --predict-test 1
# 组装成成员（写 shared/oof_qft_<name>.npy + submissions/<name>.csv）
$PY src/assemble_member.py --name qft_aux_full --prefix qft --anchor oof/mix_s31_25_oof.csv
# 栈集成检验（唯一还没做的判定）
$PY src/stack_from_log.py --base logs/stacklr_plus_ptk.json --add-ours qft_aux_full --out stacklr_qft_v1 --C 0.03
```

未跑的两个 trick 探针（各约 5 分钟）：

```bash
common="--fold-list 0 --epochs 1 --train-rows 200000 --val-rows 20000 --batch 256 --grad-ckpt 0 --predict-test 0 --force 1 --attn-mode bidir --head linear --readout last --aux-mask 0.3 --aux-weight 0.3"
$PY src/qft_s6e10.py --name capJ_extfe  $common --extra-fe 1          # 额外 9 个 FE token
$PY src/qft_s6e10.py --name capG_pseudo $common --pseudo stackteacher10_fold --pseudo-thr 0.97   # 伪标签
```
