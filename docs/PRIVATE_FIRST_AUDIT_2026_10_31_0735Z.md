# Private-first audit: two-residual and original-teacher cleaning

Snapshot: **2026-10-31T07:35Z**  
Competition: `playground-series-s6e10`  
Online representative: **B3 `a03_negstu_t05_dis01.csv`**, ref `57826387`,
public `0.96225`

No Kaggle submission was made during this audit. No new package was required:
the `kaggle` environment already has the needed pandas, XGBoost, LightGBM,
PyTorch, RepLeafGBM, PyTabKit, and Optuna packages.

## 1. Two-residual correction: closed

Tested formula:

```text
score = fold_rank(B1)
      + a * (fold_rank(B1) - fold_rank(student_seed_bag))
      + b * (fold_rank(B1) - fold_rank(noise_flip_bag))
```

where `B1 = famBag7_clean_conf` and `(a,b)` were re-selected on four folds
before scoring the fifth fold. This removes the selection bias in the earlier
full-OOF point `a=0.32,b=-0.22`.

| comparison | mean held-out fold delta | positive folds | 95% paired bootstrap CI |
| --- | ---: | ---: | ---: |
| nested two-residual vs B3 single | **+4.387e-6** | **4/5** | **[-3.287e-6, +1.398e-5]** |
| nested two-residual vs B3 seed-5 | **+2.922e-6** | **3/5** | **[-3.882e-6, +1.150e-5]** |

The selected weights stayed near the full-OOF optimum: `a=0.27–0.33`,
`b=-0.18–-0.24`. The held-out gains nevertheless do not clear the predeclared
`5e-6` gate, do not stay positive in 4/5 folds against the lower-noise B3, and
the bootstrap intervals cross zero. **Decision: close; do not create a test
candidate.**

Artifacts:

- audit code: `src/nested_residual_audit.py`
- full record: `logs/nested_residual_primary.json`
- primary checkpoint: `logs/nested_residual_primary.checkpoint.json`

## 2. Original-data teacher as a label-noise detector: closed

Hypothesis: a model trained only on the original 129,880 real surveys can
identify synthetic rows whose target contradicts an independent high-confidence
source, without reusing the ensemble teacher that produced B1/B3.

Teacher: `oof/hgb_v4_orig_oof.csv` (OOF AUC `0.960469`). We trained four
GPU XGB members with extreme teacher-conflict flipping/downweighting:

| member | change | OOF AUC |
| --- | --- | ---: |
| `xgb_origflip0025` | flip extreme 2.5% | 0.960913 |
| `xgb_origflip005` | flip extreme 5% | 0.960946 |
| `xgb_origdown0025` | downweight extreme 2.5% | 0.960891 |
| `xgb_origdown005` | downweight extreme 5% | 0.960944 |
| rank bag of four | average | **0.960984** |

Screening results:

- Best residual added to **B1** improved full OOF by at most `+1.62e-5`, but
  was **0/5 folds better than B3**; mean deltas vs B3 were
  `-1.48e-5` to `-7.24e-6`.
- Best residual added directly to **B3** improved full OOF by only
  `+1.62e-6`; it won **3/5 folds**, far below the `5e-6` and 4/5 gates.

This is a useful mechanism check but not a candidate. **Decision: close the
original-teacher label-cleaning line.**

Artifacts:

- `oof/xgb_origflip0025_oof.csv`
- `oof/xgb_origflip005_oof.csv`
- `oof/xgb_origdown0025_oof.csv`
- `oof/xgb_origdown005_oof.csv`
- corresponding test files under `submissions/`

## 3. Public-intelligence findings

### High-sounding title is not a verified score

`yuvrajlamba01/airline-passenger-satisfaction-0-96276` says `0.96276+` in its
title, but:

- its own text calls `0.96276` a **target horizon**, not a measured score;
- its historical anchor is `0.96213`;
- the final recipe gives `94%` weight to a public anchor and only `6%` to weak
  models;
- the Kaggle API returns no kernel score for this version;
- the apparent duplicate `bensonlin0731/...` also has no verified kernel score.

By contrast, `mercurydust/pas-submission` verifies at **0.96225**, but it is a
reproduction of the same `a03_X_dir175 = rank(X)+1.75*(rank(MNC3)-rank(MPC))`
candidate already represented by B3.

### Public ceiling and private risk

Recent public information is consistent with earlier local conclusions:

- The strongest public stacks converge around OOF/LB `0.9621–0.9624`.
- The current top public scores are explicitly acknowledged by at least one
  top-ranked author as public-LB probing and are expected to regress on the
  private split.
- A new “2694 to top 3%” write-up reports its final gain came from
  `stack247` plus rank averaging public builds, ending around `0.96219`.
  This is below B3's displayed public score and does not provide a new model.
- Public feature ablations reconfirm that route geometry and the original-data
  teacher are the large effects; additional same-family models mostly add
  correlated noise.

## 4. Current decision

- **Do not submit** the nested two-residual candidate.
- **Do not submit** any original-teacher cleaning variant.
- Keep B3 as the performance seat and `famBag7_clean_conf` as the private-risk
  hedge unless a genuinely new information source passes the same 5e-6,
  4/5-fold, positive-bootstrap gate.
- Further changes to the same blend formula are low expected value and would
  mostly fit OOF selection noise.
