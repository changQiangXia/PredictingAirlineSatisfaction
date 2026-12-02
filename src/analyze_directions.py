"""Direction analysis: which members are strong AND decorrelated from the current blend?

For each member in the current stack (114 log), compute:
  - single OOF AUC
  - Spearman rank correlation with the stack proxy blend (weights from the log)
Sorted by correlation ascending within strength bands.
"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
import s6e10_common as C

LOG = C.LOGS / "stacklr_candidate_TABPFN114.json"
d = json.load(open(LOG))
members = d["members"]; w = d["weights"]

truth = pd.read_csv(C.INPUT / "train.csv", usecols=[C.ID, C.TARGET])
y = truth[C.TARGET].astype(str).str.lower().eq("true").astype(int).to_numpy()

def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, np.float64), eps, 1-eps)
    return np.log(p/(1-p))

O = {}
for key in members:
    kind, name = key.split(":", 1)
    if kind == "ours":
        p = C.OOF / f"{name}_oof.csv"
        dd = pd.read_csv(p)
        o = truth[[C.ID]].merge(dd[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
    else:
        o = np.load(C.ROOT / "shared" / f"oof_{name}.npy")
    O[key] = logit(o).astype(np.float32)

Z = np.column_stack([O[k] for k in members])
mu, sd = Z.mean(0), Z.std(0) + 1e-9
wv = np.array([w[k] for k in members])
proxy = (Z - mu) / sd @ wv
print(f"proxy in-sample AUC = {roc_auc_score(y, proxy):.6f}")

rng = np.random.default_rng(0)
idx = rng.choice(len(y), 200_000, replace=False)
pr = rankdata(proxy[idx])
rows = []
for k in members:
    v = O[k][idx]
    r = spearmanr(v, proxy[idx]).statistic
    auc = roc_auc_score(y, O[k])
    rows.append((r, auc, k))
rows.sort()
print(f"{'corr':>8} {'auc':>9}  member")
for r, auc, k in rows:
    print(f"{r:8.4f} {auc:9.6f}  {k}")

# also: every shared member NOT in the stack, for a wider sweep
import glob, os
have = {k.split(":",1)[1] for k in members}
extra = []
for f in glob.glob(str(C.ROOT / "shared" / "oof_*.npy")):
    name = os.path.basename(f)[4:-4]
    if name in have: continue
    v = np.load(f).astype(np.float64)
    if len(v) != len(y): 
        print("[skip len]", name, len(v)); continue
    lv = logit(v)
    r = spearmanr(lv[idx], proxy[idx]).statistic
    auc = roc_auc_score(y, logit(v))
    extra.append((r, auc, name, "pub-notin"))
for f in glob.glob(str(C.OOF / "*_oof.csv")):
    name = os.path.basename(f)[:-8]
    if name in have: continue
    err = None
    try:
        dd = pd.read_csv(f)
    except Exception as e:
        print("[skip read]", name, e); continue
    if C.TARGET not in dd.columns: continue
    o = truth[[C.ID]].merge(dd[[C.ID, C.TARGET]], on=C.ID, how="left")[C.TARGET].to_numpy()
    if np.isnan(o).any():
        print(f"[nan] {name}"); continue
    lv = logit(o)
    r = spearmanr(lv[idx], proxy[idx]).statistic
    auc = roc_auc_score(y, lv)
    extra.append((r, auc, name, "ours-notin"))
extra.sort()
print("\n--- members not in stack ---")
print(f"{'corr':>8} {'auc':>9}  member")
for r, auc, k, tag in extra:
    print(f"{r:8.4f} {auc:9.6f}  {k} [{tag}]")
