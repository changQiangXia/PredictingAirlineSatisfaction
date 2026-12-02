#!/usr/bin/env python3
"""Q-FT: a Qwen3-0.6B transformer that reads tabular rows as token embeddings.

Follows Chris Deotte's write-up (discussion 750009): every column gets its own
embedder (column embedding + value embedding + periodic numeric embedding), the
22 vectors (21 features + CLS) are fed straight into Qwen3-0.6B as
``inputs_embeds``, and the classifier reads the CLS position.  The backbone is
frozen and adapted with LoRA; the embedders and the head are trained fully.

LoRA knobs exposed here (the part worth experimenting with):

  --lora-r / --lora-alpha / --lora-dropout   adapter size and scaling
  --lora-targets {qkv,attn,all}              where the adapters live
  --use-rslora / --use-dora                  rank-stabilised / magnitude-aware variants
  --loraplus-ratio                           LR multiplier of lora_B over lora_A (LoRA+)
  --llrd                                     layer-wise LR decay for the adapters
  --embed-lr-mult                            LR multiplier of the input embedders
  --seeds                                    train several adapters, average their predictions

Per-fold outputs follow the repo convention (``oof/<name>_f<k>_oof.csv`` and
``preds/<name>_f<k>_test.npy``) so ``src/assemble_member.py`` can pick them up.

    python src/qft_s6e10.py --name qft_v1 --fold-list 0 --epochs 1 --train-rows 20000 \
        --val-rows 5000 --batch 128 --predict-test 0
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import s6e10_common as C

PREDS = C.ROOT / "preds"
NUMERIC = ["age", "flight_distance", "departure_delay_in_minutes", "arrival_delay_in_minutes"]


# ---------------------------------------------------------------- data
def build_columns(feats: list[str]) -> list[str]:
    return feats


def prepare(fold_file: str, extra_fe: bool):
    """Return coded matrix (int64), numeric matrix (float32), vocab sizes, y, folds, ids."""
    tr, te = C.load_raw()
    feats = [c for c in te.columns if c != C.ID]
    full = pd.concat([tr[feats], te[feats]], ignore_index=True).reset_index(drop=True)
    full["arrival_delay_in_minutes"] = full["arrival_delay_in_minutes"].fillna(-1.0)

    if extra_fe:
        # Deotte's 9 engineered features (discussion 749007) as extra tokens
        fd = full["flight_distance"]
        for src in ["class", "type_of_travel", "customer_type", "age", "online_boarding",
                    "inflight_wifi_service"]:
            full[f"fe_fd_{src}"] = full.groupby("flight_distance")[src].transform("mean")
        full["fe_fd_cnt"] = full["flight_distance"].map(full["flight_distance"].value_counts()).astype(float)
        extra_cols = [c for c in full.columns if c.startswith("fe_fd_")]
    else:
        extra_cols = []

    cat_cols = [c for c in feats if c not in NUMERIC] + extra_cols
    codes = np.zeros((len(full), len(cat_cols)), dtype=np.int64)
    vocab = []
    for j, c in enumerate(cat_cols):
        v = full[c]
        if v.dtype.kind == "f":
            v = v.round(4)
        u, inv = np.unique(v.astype(str).to_numpy(), return_inverse=True)
        codes[:, j] = inv
        vocab.append(len(u) + 1)

    num = np.zeros((len(full), len(NUMERIC)), dtype=np.float32)
    for j, c in enumerate(NUMERIC):
        v = full[c].astype(float).to_numpy()
        mu, sd = np.nanmean(v), np.nanstd(v) or 1.0
        num[:, j] = np.nan_to_num((v - mu) / sd, nan=0.0)

    n_tr = len(tr)
    y = tr[C.TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy()
    folds = pd.read_csv(C.INPUT / fold_file, usecols=[C.FOLD])[C.FOLD].to_numpy()
    return (codes[:n_tr], codes[n_tr:], num[:n_tr], num[n_tr:], vocab,
            cat_cols + NUMERIC, y, folds, tr[C.ID].to_numpy(), te[C.ID].to_numpy())


# ---------------------------------------------------------------- model
class NumericEmbedder(nn.Module):
    """Periodic features (sin/cos at learned frequencies) -> MLP, as in RealMLP."""

    def __init__(self, hidden: int, n_freqs: int = 32, mlp: int = 64):
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_freqs) * 0.5)
        self.net = nn.Sequential(nn.Linear(2 * n_freqs, mlp), nn.SiLU(), nn.Linear(mlp, hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B]
        z = 2 * math.pi * x[:, None] * self.freqs[None, :]
        return self.net(torch.cat([torch.sin(z), torch.cos(z)], dim=1))


class RowEmbedder(nn.Module):
    """Column + value/numeric sum, RMS-normalised to the backbone's embedding scale."""

    def __init__(self, vocab: list[int], hidden: int, col_init: torch.Tensor, rms_target: float = 0.03,
                 token_order: str = "cls_last"):
        super().__init__()
        self.token_order = token_order
        self.n_cat = len(vocab)
        self.val = nn.ModuleList([nn.Embedding(v, hidden) for v in vocab])
        for e in self.val:
            nn.init.normal_(e.weight, std=0.02)
        self.num = nn.ModuleList([NumericEmbedder(hidden) for _ in range(len(NUMERIC))])
        self.col = nn.Parameter(col_init.clone())
        self.cls = nn.Parameter(torch.randn(1, hidden) * 0.02)
        self.norm = nn.RMSNorm(hidden) if hasattr(nn, "RMSNorm") else nn.LayerNorm(hidden)
        self.rms_target = rms_target

    def forward(self, codes: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        h = self.forward_parts(codes, nums)
        b = h.shape[0]
        cls = self.cls_expand(b)
        if self.token_order == "cls_first":
            return torch.cat([cls, h], dim=1)
        return torch.cat([h, cls], dim=1)

    def cls_expand(self, b: int) -> torch.Tensor:
        return self.norm(self.cls).expand(b, -1).unsqueeze(1)

    def forward_parts(self, codes: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        b = codes.shape[0]
        parts = [self.col[i].expand(b, -1) + self.val[i](codes[:, i]) for i in range(self.n_cat)]
        for j, m in enumerate(self.num):
            parts.append(self.col[self.n_cat + j].expand(b, -1) + m(nums[:, j]))
        h = torch.stack(parts, dim=1)                       # [B, n_feat, H]
        h = self.norm(h)
        rms = h.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        return h * (self.rms_target / rms)


class QFT(nn.Module):
    def __init__(self, backbone, embedder: RowEmbedder, hidden: int, token_order: str = "cls_last",
                 readout: str = "last", head: str = "linear", pos_mode: str = "rope",
                 n_tokens: int = 22, token_dropout: float = 0.0, yes_id: int | None = None,
                 no_id: int | None = None, vocab: list[int] | None = None, aux: bool = False):
        super().__init__()
        self.backbone = backbone
        self.embedder = embedder
        self.token_order = token_order
        self.readout = readout
        self.head_kind = head
        self.token_dropout = token_dropout
        self._aux_logits = None
        self.aux_heads = nn.ModuleList([nn.Linear(hidden, v) for v in (vocab or [])]) if aux else None
        self.yes_id, self.no_id = yes_id, no_id
        self.pos = nn.Parameter(torch.randn(n_tokens, hidden) * 0.02) if "learn" in pos_mode else None

        feat_dim = hidden * (2 if readout == "cls+mean" else 1)
        self.feat_dim = feat_dim
        if head == "linear":
            self.head = nn.Linear(feat_dim, 1)
        elif head == "mlp":
            self.head = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hidden), nn.SiLU(),
                                      nn.Linear(hidden, 1))
        elif head == "multi":
            self.head = nn.ModuleList([nn.Linear(feat_dim, 1) for _ in range(4)])
        elif head == "verbalizer":
            self.head = None
        else:
            raise SystemExit(f"unknown head {head}")
        if isinstance(self.head, nn.Linear):
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def _pool(self, h: torch.Tensor) -> torch.Tensor:
        cls_idx = 0 if self.token_order == "cls_first" else h.shape[1] - 1
        if self.readout == "last":
            return h[:, -1, :]
        if self.readout == "cls":
            return h[:, cls_idx, :]
        if self.readout == "mean":
            return h.mean(dim=1)
        if self.readout == "cls+mean":
            return torch.cat([h[:, cls_idx, :], h.mean(dim=1)], dim=1)
        raise SystemExit(f"unknown readout {self.readout}")

    def forward(self, codes, nums, bidirectional: bool = True, train: bool = False,
                perm: torch.Tensor | None = None, mask_col: torch.Tensor | None = None):
        if mask_col is None:
            emb = self.embedder(codes, nums)
        else:
            parts = self.embedder.forward_parts(codes, nums)
            ar = torch.arange(parts.shape[0], device=parts.device)
            parts[ar, mask_col] = 0.0            # drop one feature token per row
            if perm is not None:
                parts = parts[:, perm]
            emb = torch.cat([parts, self.embedder.cls_expand(parts.shape[0])], dim=1)
        if perm is not None and mask_col is None:
            feats, cls = emb[:, :-1], emb[:, -1:]
            if self.token_order == "cls_first":
                feats, cls = emb[:, 1:], emb[:, :1]
            emb = torch.cat([cls, feats[:, perm]] if self.token_order == "cls_first" else [feats[:, perm], cls], dim=1)
        if self.pos is not None:
            emb = emb + self.pos.unsqueeze(0)
        if train and self.token_dropout > 0:
            keep = (torch.rand(emb.shape[:2], device=emb.device) > self.token_dropout).to(emb.dtype)
            emb = emb * keep.unsqueeze(-1)
        mask = None
        if bidirectional:
            b, l = emb.shape[:2]
            mask = torch.zeros(b, 1, l, l, dtype=emb.dtype, device=emb.device)
        out = self.backbone(inputs_embeds=emb, attention_mask=mask, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[-1]
        if self.aux_heads is not None and mask_col is not None:
            pooled = self._pool(h)
            self._aux_logits = [head(pooled) for head in self.aux_heads]
        if self.head_kind == "verbalizer":
            logits = self.backbone.get_output_embeddings()(self._pool(h)).float()
            return (logits[:, self.yes_id] - logits[:, self.no_id])
        features = self._pool(h)
        if self.head_kind == "multi":
            return torch.stack([hd(features).squeeze(-1) for hd in self.head], 0).mean(0)
        return self.head(features).squeeze(-1)


def column_init_vectors(backbone, tokenizer, names: list[str], hidden: int) -> torch.Tensor:
    """Initialise column embeddings from the backbone's word vectors of the column names."""
    emb = backbone.get_input_embeddings().weight.detach()
    vecs = []
    for n in names:
        ids = tokenizer(f" {n.replace('_', ' ')}", add_special_tokens=False)["input_ids"]
        v = emb[torch.tensor(ids, device=emb.device)].mean(0) if ids else torch.zeros(hidden, device=emb.device)
        vecs.append(v.float())
    return torch.stack(vecs)


# ---------------------------------------------------------------- training helpers
def make_optimizer(model: QFT, lora_lr: float, loraplus_ratio: float, embed_lr_mult: float,
                   weight_decay: float, llrd: float, n_layers: int) -> torch.optim.Optimizer:
    groups: dict[str, dict] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr, wd = lora_lr, weight_decay
        if "embedder" in n or n.startswith("head"):
            lr = lora_lr * embed_lr_mult
        elif "lora_B" in n and loraplus_ratio != 1.0:
            lr = lora_lr * loraplus_ratio
        m = None
        if llrd != 1.0 and "lora_" in n:
            for k in range(n_layers):
                if f".{k}." in n:
                    m = llrd ** (n_layers - 1 - k)
                    break
            m = 1.0 if m is None else m
        else:
            m = 1.0
        key = f"{lr*m:.3e}|{wd}"
        g = groups.setdefault(key, {"params": [], "lr": lr * m, "weight_decay": wd})
        g["params"].append(p)
    return torch.optim.AdamW(list(groups.values()), betas=(0.9, 0.999))


def lr_at(step: int, total: int, base: float, warmup_frac: float = 0.1) -> float:
    w = max(1, int(total * warmup_frac))
    if step < w:
        return base * (step + 1) / w
    p = (step - w) / max(1, total - w)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def predict(model: QFT, codes: np.ndarray, nums: np.ndarray, batch: int, autocast: bool,
            bidirectional: bool = True, tta: int = 0, seed: int = 0) -> np.ndarray:
    model.eval()
    n_feat = model.embedder.col.shape[0]          # number of feature tokens (categorical + numeric)
    rng = np.random.default_rng(seed)
    perms = [None] + [torch.from_numpy(rng.permutation(n_feat)).cuda() for _ in range(tta)]
    out = np.zeros(len(codes), dtype=np.float64)
    with torch.no_grad():
        for perm in perms:
            for i in range(0, len(codes), batch):
                c = torch.from_numpy(codes[i:i + batch]).cuda()
                n = torch.from_numpy(nums[i:i + batch]).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                    logit = model(c, n, bidirectional=bidirectional, perm=perm).float()
                out[i:i + batch] += logit.sigmoid().double().cpu().numpy() / len(perms)
    return out


class EMA:
    """Exponential moving average of the trainable tensors (embedders, adapters, head)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.t = 0
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module):
        # debiased schedule: early steps follow the live weights, then settle on self.decay.
        # without it a short run stays ~30% random init and the EMA copy scores near chance.
        self.t += 1
        d = min(self.decay, (1.0 + self.t) / (10.0 + self.t))
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach(), alpha=1 - d)

    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        for n, p in model.named_parameters():
            if n in self.shadow:
                p.copy_(self.shadow[n])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--fold-list", nargs="*", type=int, default=None)
    ap.add_argument("--fold-file", default="train_folds.csv")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA LR")
    ap.add_argument("--embed-lr-mult", type=float, default=5.0)
    ap.add_argument("--loraplus-ratio", type=float, default=1.0)
    ap.add_argument("--llrd", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-targets", default="qkv", choices=["qkv", "attn", "all"])
    ap.add_argument("--use-rslora", type=int, default=0)
    ap.add_argument("--use-dora", type=int, default=0)
    ap.add_argument("--attn-mode", default="bidir", choices=["causal", "bidir"],
                    help="causal = the LLM's default left-to-right mask; bidir = all 22 tokens see each other")
    ap.add_argument("--token-order", default="cls_last", choices=["cls_first", "cls_last"])
    ap.add_argument("--readout", default="last", choices=["last", "cls", "mean", "cls+mean"])
    ap.add_argument("--head", default="linear", choices=["linear", "mlp", "last+mean", "multi", "verbalizer"])
    ap.add_argument("--pos-mode", default="rope", choices=["rope", "rope+learned"],
                    help="Qwen's RoPE is always active; 'rope+learned' adds a learned per-column vector")
    ap.add_argument("--token-dropout", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay for trainable weights (0 = off)")
    ap.add_argument("--pseudo", default="", help="prefix of fold-safe teacher pseudo labels in external/ (e.g. stackteacher)")
    ap.add_argument("--pseudo-thr", type=float, default=0.97)
    ap.add_argument("--aux-mask", type=float, default=0.0,
                    help="fraction of steps that also run the masked-feature auxiliary task")
    ap.add_argument("--aux-weight", type=float, default=0.3)
    ap.add_argument("--mixup", type=float, default=0.0, help="Beta(a,a) mixup on token embeddings (0 = off)")
    ap.add_argument("--tta", type=int, default=0, help="average predictions over N random column permutations at inference")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--extra-fe", type=int, default=0)
    ap.add_argument("--train-rows", type=int, default=0)
    ap.add_argument("--val-rows", type=int, default=0)
    ap.add_argument("--predict-test", type=int, default=1)
    ap.add_argument("--grad-ckpt", type=int, default=1)
    ap.add_argument("--force", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.head == "verbalizer" and args.readout not in ("cls", "last"):
        print(f"[warn] verbalizer head needs a single hidden vector; forcing readout=cls (was {args.readout})")
        args.readout = "cls"
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    PREDS.mkdir(exist_ok=True)
    (codes_tr, codes_te, num_tr, num_te, vocab, names, y, folds,
     train_ids, test_ids) = prepare(args.fold_file, bool(args.extra_fe))
    print(f"[info] rows tr={len(codes_tr):,} te={len(codes_te):,} | {len(names)} feature tokens "
          f"(+CLS) | vocab max {max(vocab)}", flush=True)

    fl = sorted(int(k) for k in np.unique(folds))
    if args.fold_list:
        fl = [k for k in fl if k in set(args.fold_list)]

    rng = np.random.default_rng(0)
    for k in fl:
        oof_path = C.OOF / f"{args.name}_f{k}_oof.csv"
        test_path = PREDS / f"{args.name}_f{k}_test.npy"
        if not args.force and oof_path.exists() and (not args.predict_test or test_path.exists()):
            print(f"[skip] fold {k}", flush=True)
            continue

        a = np.where(folds != k)[0]
        b = np.where(folds == k)[0]
        if args.train_rows and len(a) > args.train_rows:
            a = rng.choice(a, args.train_rows, replace=False)
        b_eval = b if not args.val_rows else rng.choice(b, min(args.val_rows, len(b)), replace=False)

        codes_fit, num_fit, y_fit = codes_tr[a], num_tr[a], y[a]
        if args.pseudo:
            pf = C.ROOT / "external" / f"{args.pseudo}{k}.csv"
            if not pf.exists():
                raise SystemExit(f"pseudo file missing: {pf}")
            d = pd.read_csv(pf)
            col = "satisfaction" if "satisfaction" in d.columns else [c for c in d.columns if c != "id"][0]
            s = d.set_index("id")[col].reindex(test_ids)
            if s.isna().any():
                raise SystemExit(f"{pf}: {int(s.isna().sum())} test ids missing")
            pv = s.to_numpy(float)
            sel = np.abs(pv - 0.5) > (args.pseudo_thr - 0.5)
            codes_fit = np.vstack([codes_fit, codes_te[sel]])
            num_fit = np.vstack([num_fit, num_te[sel]])
            y_fit = np.concatenate([y_fit, (pv[sel] > 0.5).astype(int)])
            print(f"[fold {k}] +{int(sel.sum()):,} pseudo rows (|p-0.5|>{args.pseudo_thr-0.5:.2f}) "
                  f"-> {len(y_fit):,} training rows", flush=True)

        p_val = np.zeros(len(b_eval))
        p_te = np.zeros(len(codes_te))
        t0 = time.time()
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            tokenizer = AutoTokenizer.from_pretrained(args.model)
            backbone = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
            hidden = backbone.config.hidden_size
            if args.grad_ckpt:
                backbone.gradient_checkpointing_enable()
                backbone.config.use_cache = False

            targets = {"qkv": ["q_proj", "k_proj", "v_proj"],
                       "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
                       "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}[args.lora_targets]
            lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                              target_modules=targets, bias="none", task_type=None,
                              use_rslora=bool(args.use_rslora), use_dora=bool(args.use_dora))
            backbone = get_peft_model(backbone, lcfg)
            backbone.print_trainable_parameters()

            col_init = column_init_vectors(backbone.get_base_model(), tokenizer, names, hidden)
            embedder = RowEmbedder(vocab, hidden, col_init, token_order=args.token_order).cuda()
            yes_id = tokenizer(" Yes", add_special_tokens=False)["input_ids"][0]
            no_id = tokenizer(" No", add_special_tokens=False)["input_ids"][0]
            model = QFT(backbone, embedder, hidden, token_order=args.token_order, readout=args.readout,
                        head=args.head, pos_mode=args.pos_mode, n_tokens=len(names) + 1,
                        token_dropout=args.token_dropout, yes_id=yes_id, no_id=no_id,
                        vocab=vocab, aux=args.aux_mask > 0).cuda()
            ema = EMA(model, args.ema) if args.ema > 0 else None
            bidi = args.attn_mode == "bidir"

            opt = make_optimizer(model, args.lr, args.loraplus_ratio, args.embed_lr_mult,
                                 0.01, args.llrd, backbone.config.num_hidden_layers)
            steps_per_epoch = max(1, len(y_fit) // args.batch)
            total = int(steps_per_epoch * args.epochs)
            base_lrs = [g["lr"] for g in opt.param_groups]
            step = 0
            model.train()
            perm_all = rng.permutation(len(y_fit))
            for ep in range(int(math.ceil(args.epochs))):
                nb = int(steps_per_epoch * min(1.0, args.epochs - ep)) if ep == int(math.ceil(args.epochs)) - 1 else steps_per_epoch
                for si in range(nb):
                    idx = perm_all[si * args.batch:(si + 1) * args.batch]
                    if len(idx) < 2:
                        continue
                    for g, bl in zip(opt.param_groups, base_lrs):
                        g["lr"] = lr_at(step, total, bl)
                    c = torch.from_numpy(codes_fit[idx]).cuda()
                    n = torch.from_numpy(num_fit[idx]).cuda()
                    yb = torch.from_numpy(y_fit[idx].astype(np.float32)).cuda()
                    mask_col = None
                    if args.aux_mask > 0 and rng.random() < args.aux_mask:
                        mask_col = torch.from_numpy(rng.integers(0, len(vocab), size=len(idx))).cuda()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        if args.mixup > 0:
                            lam = float(rng.beta(args.mixup, args.mixup))
                            pi = torch.randperm(len(idx), device="cuda")
                            c2, n2, y2 = c[pi], n[pi], yb[pi]
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=False):
                                e1 = model.embedder(c, n)
                                e2 = model.embedder(c2, n2)
                                emb = lam * e1.float() + (1 - lam) * e2.float()
                            out = model.backbone(inputs_embeds=emb.to(torch.bfloat16),
                                                 attention_mask=torch.zeros(len(idx), 1, emb.shape[1], emb.shape[1],
                                                                            dtype=torch.bfloat16, device="cuda")
                                                 if bidi else None,
                                                 output_hidden_states=True, use_cache=False)
                            feat = model._pool(out.hidden_states[-1])
                            logit = model.head(feat.float()).squeeze(-1)
                            yb = lam * yb + (1 - lam) * y2
                        else:
                            logit = model(c, n, bidirectional=bidi, train=True, mask_col=mask_col)
                        loss = nn.functional.binary_cross_entropy_with_logits(logit.float(), yb)
                        if mask_col is not None and model.aux_heads is not None:
                            aux = model._aux_logits
                            per_col = []
                            for j in range(len(vocab)):
                                sel = mask_col == j
                                if bool(sel.any()):
                                    per_col.append(nn.functional.cross_entropy(aux[j][sel], c[sel, j].long()))
                            if per_col:
                                loss = loss + args.aux_weight * torch.stack(per_col).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if ema is not None:
                        ema.update(model)
                    step += 1
                    if si % 200 == 0:
                        print(f"[fold {k} seed {seed}] ep{ep} {si}/{nb} loss {loss.item():.4f} "
                              f"({time.time()-t0:.0f}s)", flush=True)
            if ema is not None:
                ema.copy_to(model)
            p_val += predict(model, codes_tr[b_eval], num_tr[b_eval], args.batch * 2, True, bidi,
                             args.tta, seed) / len(args.seeds)
            if args.predict_test:
                p_te += predict(model, codes_te, num_te, args.batch * 2, True, bidi,
                                args.tta, seed) / len(args.seeds)
            del model, backbone, embedder, opt
            torch.cuda.empty_cache()

        auc = float(roc_auc_score(y[b_eval], p_val))
        print(f"[fold {k}] val AUC {auc:.6f} | {(time.time()-t0)/60:.1f} min "
              f"| peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)
        pd.DataFrame({"id": train_ids[b_eval], C.TARGET: p_val}).to_csv(oof_path, index=False)
        if args.predict_test:
            np.save(test_path, p_te)
        del p_te
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
