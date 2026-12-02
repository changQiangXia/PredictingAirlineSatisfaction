# TK-based candidate pool (2026-10-31)

Last updated: **2026-10-31 05:30 UTC**.

## Why tk_tiny6/tk_tiny12 score highly

The original generation commands were recovered from the local Codex history.

```text
tk_tiny6  = 0.94 * ref_t3 + 0.02 * TabPFN35 + 0.02 * KumoLarge + 0.02 * XGB
tk_tiny12 = 0.88 * ref_t3 + 0.04 * TabPFN35 + 0.04 * KumoLarge + 0.04 * XGB
```

Observed public scores:

| candidate | public | interpretation |
| --- | ---: | --- |
| `ref_t3` | 0.96223 | surface anchor |
| `tk_tiny6` | 0.96222 | 6% positive weak-model injection |
| `tk_tiny12` | 0.96220 | 12% positive weak-model injection |

The score is inherited from the T3 anchor. Increasing the positive dose of the
three single models monotonically reduced the public score. This is consistent
with the T3 construction: T3 already pushes away from those weaker models.
TK6/TK12 move part-way back toward them.

## New public direction

The latest ENDGAME notebook reports:

```text
a03 = rank(ref_t3) + 1.75 * (rank(MNC3) - rank(MPC))
public = 0.96225
```

The direction is new relative to T3. `k=1.5, 1.75, 2.0` form a public plateau
at 0.96225; `k=3.0` falls to 0.96223.

This remains a public-LB-selected row-block direction and has no OOF support.

## Candidate pool

All files below pass row count, ID order, finite-value, and range checks.

### Negative weak-model direction

`Dweak = mean(rank(TabPFN35), rank(KumoLarge), rank(XGB))`

```text
less(c) = rank(a03) + c * (rank(a03) - Dweak)
```

| candidate | c | md5 | rho(a03) |
| --- | ---: | --- | ---: |
| `a03_less02.csv` | 0.02 | `6a9390f67e28b09ab89f6a966156da3a` | 0.999993 |
| **`a03_less03.csv`** | **0.03** | **`0ca0e96fc74ab1d11514412f99d68af0`** | **0.999984** |
| `a03_less05.csv` | 0.05 | `1f9341cd9b1582d42fd6d577a1f6e62b` | 0.999956 |

Primary hypothesis: because the positive injection reduced the score, a small
negative step can recover or improve on 0.96225.

Observed:

| candidate | ref | public | decision |
| --- | ---: | ---: | --- |
| `a03_less03` | 57825147 | 0.96225 | same displayed score as a03; no evidence to increase `c` |

The first negative-direction probe held the anchor but did not improve it.
Per the kill rule, do not submit `less05` or escalate blindly.

The 2026-10-31 03:33 UTC full leaderboard provides a finer tie-break signal:

- public `a03` at 0.96225 ranks **28th within the tied score group**;
- our `a03_less03` at 0.96225 ranks **40th within the same group**.

Therefore the unrounded public score moved in the wrong direction. The
negative-weak line is closed, despite the rounded display staying at 225.

### OOF hedge direction

`famBag7_clean_conf` folds famBag7 with an OOF-selected confidence gate toward
the clean-247 stack. Its fold-mean OOF is 0.96298172 and its submitted public
score is 0.96193.

| candidate | hedge weight | md5 | rho(a03) |
| --- | ---: | --- | ---: |
| `a03_hedge02.csv` | 2% | `a6c93eaf422020764f9e2313c67f797f` | 0.990273 |
| **`a03_hedge05.csv`** | **5%** | **`6d485367ab23b7e0e0cfb9554e4fd459`** | **0.990273** |
| `a03_hedge10.csv` | 10% | `a1b76d977ead2d4299261b417f666e50` | 0.990273 |
| `a03_hedge_conf.csv` | 0-10%, confidence-gated | `e49e7e2d810ad0211e10e3e6b0a31c10` | 0.990273 |
| `a03_hedge_conf02.csv` | 0-4%, confidence-gated | `a1eef9032842dbcbf17a630634209305` | 0.990273 |
| `a03_hedge_conf01.csv` | 0-2%, confidence-gated | `edc87e765b0829b56dab1865373ba885` | 0.990273 |
| **`a03_hedge_dis01.csv`** | **0.1-3%, disagreement-gated** | **`6371236b03f1850c3b47c484cebc97e6`** | **0.990273** |
| `a03_hedge_dis02.csv` | 0.2-6%, disagreement-gated | `42afa88e30b97e9a90bf6732a3118e78` | 0.990273 |
| `a03_hedge_dis015.csv` | 0.1-4.5%, disagreement-gated | `5a72a173d0d42c1d16c0c85cc80b2dd7` | 0.990273 |

Direction diagnosis (rank-vector differences relative to a03):

| direction pair | correlation |
| --- | ---: |
| own hedge vs away-from-weak trio | -0.5639 |
| own hedge vs MNC3-MPC | -0.2058 |
| away-from-weak trio vs MNC3-MPC | 0.1310 |

The own hedge is not a free orthogonal gain on the public split; it points
partly back toward the models that a03 intentionally pushed away from. This is
why a global hedge injection is risky. `a03_hedge_conf01` only modifies the
middle score region, where the independent OOF stack previously helped.

An OOF proxy comparison (`mix_s31_25` as anchor proxy vs
`famBag7_clean_conf`) shows the own hedge improves the proxy in every
disagreement decile of its two internal pillars. The improvement grows toward
high disagreement; the top decile was about `+1.5e-3` in local AUC. This
motivates a disagreement-gated injection:

| candidate | hedge weight | rho vs a03 | mean rank shift |
| --- | ---: | ---: | ---: |
| **`a03_hedge_dis01.csv`** | 0.1%-3% | 0.99999754 | 94.7 |
| `a03_hedge_dis02.csv` | 0.2%-6% | 0.99999014 | 189.2 |

`a03_hedge_dis01` is now the preferred own-asset probe: it uses the OOF-derived
regime rather than an arbitrary global dose and keeps public displacement tiny.

### Own-asset result

`a03_hedge_dis01` was submitted as ref **57825371**. The public display remained
0.96225, but its rank within the 225 group improved from about **40 to 18**.
This is direct evidence that the own-OOF disagreement gate improved the
unrounded public score without crossing a display threshold.

The next experiment is a one-knob dose step, `a03_hedge_dis015`:
base hedge 1.5%, gate 1.5%, maximum hedge 4.5%.

## Trained own asset: a03 tail student

A new XGBoost student was trained with hard pseudo-labels only from the
extreme 5% of a03 test rankings. Training rows retain their real labels; OOF is
evaluated only on real labels.

| item | value |
| --- | ---: |
| student fold-mean OOF | 0.9607945 |
| rho vs famBag7_clean_conf | 0.972127 |
| best negative blend weight | -0.100 |
| enhanced hedge fold-mean OOF | **0.9630052** |
| hedge gain | **+2.37e-5** |
| paired DeLong | **z=3.82** |

Five cross-fitted meta-fold seeds selected weights from -0.09 to -0.11 and all
showed a positive gain. A CatBoost student had lower correlation (0.9647) but
only about +1.5e-5 gain, so it was rejected.

Artifacts:

- student test: `submissions/a03_tail_s05_w05.csv`
- enhanced hedge: `submissions/fam_clean_negstu_t05.csv`
- enhanced-hedge md5: `45584d317606aba58ba827e00467370e`
- a03 disagreement-gated candidate:
  `submissions/a03_negstu_t05_dis01.csv`
- candidate md5: `27240120bf01a49ce6803f827d91778a`
- candidate rho against enhanced hedge: 0.990043

This candidate is prepared but not submitted. It supersedes
`a03_hedge_dis015` as the preferred next own-asset experiment.

### Further trained-asset audit

Feature and capacity A/B for the tail student:

| student input/config | OOF | negative-correction gain over B |
| --- | ---: | ---: |
| full 115 features, depth 8 | 0.960789 | **+2.37e-5** |
| no `om_*` | 0.960751 | +2.07e-5 |
| core route/teacher | 0.960773 | +1.88e-5 |
| raw features | 0.957831 | +0.42e-5 |
| depth 6, 800 trees | 0.960738 | +2.40e-5 |
| depth 10, 400 trees | 0.960733 | +2.32e-5 |

The differences among the top full-feature variants are below practical
significance; keep the simpler original tail student.

A full-rank pseudo-label student scored 0.960917 but its negative direction
gained only +0.64e-5. A high-disagreement-only student gained +1.22e-5. Both
were rejected.

Additional function-class checks:

| student | OOF | best negative gain |
| --- | ---: | ---: |
| XGBoost tail | 0.960789 | **+2.37e-5** |
| CatBoost tail | 0.960310 | +1.54e-5 |
| RealMLP tail | 0.960582 | +1.54e-5 |
| B1-teacher XGB tail | 0.960816 | +2.17e-5 |

LightGBM GPU was unavailable: the CUDA build failed and the OpenCL backend was
not compiled. These variants are closed; do not spend more time training the
same information in another framework.

### Five-seed student bag

Two additional XGB students with the same best config and different seed
offsets were trained. A five-seed rank average student has:

- fold-mean OOF: 0.9609011;
- negative-correction gain over B1: **+2.50e-5**;
- five outer meta-fold seeds all improved in **5/5 folds**;
- enhanced hedge OOF: **0.9630067**;
- paired DeLong against B1: **z=3.98**.

Artifacts:

- `submissions/fam_clean_negstu_seedavg5.csv`
- `submissions/a03_negstu5_dis01.csv`
- candidate md5: `3c2a6b641aa1c9d9296e25b3ef048d7d`

This supersedes the single-seed B3 candidate as the next own-asset candidate.

### Conditional Bmix

The trained correction helps mainly where `famBag7` and clean247 disagree.
`fam_clean_condstu_top40` uses the trained B3 hedge only on the top 40% of
training disagreement, retaining B1 elsewhere:

| item | value |
| --- | ---: |
| B1 OOF | 0.9629817 |
| Bmix OOF | **0.9630042** |
| gain | **+2.35e-5** |
| paired DeLong | **z=5.08** |
| meta-fold seeds positive | 4/5 or 5/5 per seed |

Final a03 candidate from Bmix:

- file: `submissions/a03_condstu_top40_dis01.csv`
- md5: `03969b8a0115ba99d441cba4212909d2`
- format: PASS
- status: prepared, not submitted

Online feedback:

| candidate | ref | display | decision |
| --- | ---: | ---: | --- |
| `a03_hedge_dis01` | 57825371 | 0.96225 | B1, confirmed weaker than B3 |
| `a03_negstu_t05_dis01` | 57826387 | 0.96225 | **B3, user-confirmed current strongest** |

The public display ties several candidates at 0.96225. The user directly
confirmed that B3 is stronger than B1, so B3 remains the reference despite the
unreliable cross-time tie ordering. Bmix was submitted after B3 and did not
replace it.

Follow-up: `a03_condstu_top40_dis01` (ref 57826961) was submitted but did not
replace the team representative. The leaderboard still selected B3
(`a03_negstu_t05_dis01`, ref 57826387). Treat B3 as the current strongest
online own-asset candidate; Bmix is closed.

A recursive student trained from B3 itself gained only +2.14e-5 and was
rejected. No further student-teacher recursion will be attempted.

### Honest negative correction against clean-292

`clean292_member_member` is a 292-member logistic stack whose OOF is made by
the standard `stack_lr.py` protocol: fit on four folds, score the held-out fold.
Its nested OOF AUC is `0.9623677`; the figure is not an in-sample fit. The
public test file is `submissions/mega_clean331_c003.csv`.

Starting from the five-seed B3 hedge, subtract a small dose of clean-292:

```text
B4(c) = rank(B3seed5) + c * (rank(B3seed5) - rank(clean292))
```

Paired OOF results:

| c | pooled OOF | gain vs B3seed5 | folds positive |
| ---: | ---: | ---: | ---: |
| 0.10 | 0.9630324 | +2.62e-5 | 5/5 |
| 0.20 | 0.9630513 | +4.51e-5 | 5/5 |
| 0.30 | 0.9630627 | +5.66e-5 | 5/5 |
| **0.40** | **0.9630665** | **+6.03e-5** | **5/5** |
| 0.50 | 0.9630613 | +5.51e-5 | 5/5 |

At `c=0.40`, the global correction has paired DeLong **z=4.79**; the
segment-restricted candidate used below has **z=5.55**.
Leave-one-fold-out weight selection chose `c=0.40` in 5/5 outer folds and
improved each held-out fold by `+2.65e-5` to `+9.48e-5`.

The gain is concentrated in the two large loyal segments:

| segment | rows (train) | gain at c=0.40 | folds positive |
| --- | ---: | ---: | ---: |
| Business / Business travel / Loyal | 294,376 | +4.10e-4 | 5/5 |
| Eco / Personal Travel / Loyal | 185,691 | +3.55e-4 | 5/5 |
| Eco / Business travel / disloyal | 76,070 | -2.84e-5 | 3/5 |
| Eco Plus | 30,019 | -6.18e-5 | 3/5 |

Therefore the prepared candidate applies the correction only to the two loyal
segments, where 205,910 test rows are affected. Restricting the correction
raises the OOF gain slightly to **+6.27e-5** and remains **5/5** folds positive.

Prepared candidates, all format-checked but not submitted:

| candidate | base | c | group | rho vs B3 | md5 |
| --- | --- | ---: | --- | ---: | --- |
| `a03_negweak_seg_c25` | `a03_negstu5_dis01` | 0.25 | loyal | 0.999699 | `19e07c17d7c495a4850c3eafb36f6855` |
| `a03_negweak_seg_c30` | `a03_negstu5_dis01` | 0.30 | loyal | 0.999569 | `6f5cd99bd399304ed846c108a1121026` |
| **`a03_negweak_seg_c40`** | **`a03_negstu5_dis01`** | **0.40** | **loyal** | **0.999243** | **`5bf7834e301a3054ea8c0d2c5eedd4da`** |
| `a03_negweak_all_c40` | `a03_negstu5_dis01` | 0.40 | global | 0.998921 | `0907e3c79d82421292cf494ccfe2321c` |

`a03_negweak_seg_c40` was the first viable version of this correction. It is
superseded by the jointly selected `c=0.60` candidates below, but remains
available as a lower-displacement fallback.

### Joint residual selection and stronger challenger

The clean-292 correction and the tail-student correction interact. A full
leave-one-fold search was therefore run over:

```text
base(wa) = (1 - wa) * rank(B1) + wa * rank(student)
joint(wa, c) = base(wa) + c * (base(wa) - rank(clean292))
```

with the correction restricted to the two loyal segments. The optimum is an
interior, seed-stable region, not a grid edge:

| wa | c | pooled OOF | folds positive | min fold gain over B1 |
| ---: | ---: | ---: | ---: | ---: |
| -0.020 | 0.60 | 0.96308521 | 5/5 | +8.28e-5 |
| -0.030 | 0.60 | 0.96308617 | 5/5 | +8.27e-5 |
| **-0.040** | **0.60** | **0.96308627** | **5/5** | **+8.16e-5** |
| -0.050 | 0.60 | 0.96308535 | 5/5 | +7.96e-5 |
| -0.060 | 0.60 | 0.96308323 | 5/5 | +7.63e-5 |

Leave-one-fold selection chose `wa=-0.05` once and `wa=-0.03/-0.04` four
times, with `c=0.60` in the expanded grid. The selected held-out gain over B1
was `+8.16e-5` to `+1.29e-4`.

For a stronger anchor-to-test mapping, the final candidate applies the residual
directly inside the loyal segments:

```text
score = rank(B1)
      + 0.04 * (rank(B1) - rank(student))
      + 0.60 * (rank(B1) - rank(clean292))
```

This is a close segment-only equivalent to the jointly selected formula and
avoids applying the student correction to Eco Plus or other mixed segments.

Prepared candidates:

| candidate | formula | OOF | gain vs B1 | folds | md5 |
| --- | --- | ---: | ---: | ---: | --- |
| **`a03_dualneg_seg_a004_c060`** | base B1 + student 0.04 + clean292 0.60 | **0.96308334** | **+1.02e-4** | **5/5** | **`b8a5674e2abb2ecec7586332784627a9`** |
| `a03_negweak_seg_c60` | base B1 + clean292 0.60 | 0.96308016 | +9.92e-5 | 5/5 | `99ed9af7667907d7b1d170d6f1b2bde5` |

For the dual candidate, paired DeLong against B1 is **z=6.29**, and against
the five-seed B3 hedge it is **z=5.20**. Paired bootstrap over the full OOF
gives `+1.024e-4`, 95% CI `[+7.64e-5, +1.388e-4]`, P(better)=`1.000`.
At a public-test-sized 60k sample, the bootstrap CI is
`[-4.3e-6, +2.152e-4]`, P(better)=`0.965`; a public probe can therefore
remain inside display noise even if the private direction is real.

The five raw XGB student seeds give gains of `+1.02e-4` to `+1.03e-4` over B1,
all with 5/5 folds positive. The extra student component over the simpler
`a03_negweak_seg_c60` is only `+3e-6` (DeLong z=1.57), so the dual candidate is
the performance-first choice and `a03_negweak_seg_c60` is the lower-complexity
fallback.

OOF scale audit: the components were additionally ranked independently within
each validation fold before combining, removing any cross-fold scale advantage.
The dual candidate remains `0.9630850`, still 5/5 folds positive, and its gain
over fold-normalized B1 is `+1.033e-4` with DeLong **z=6.41**. This confirms
the correction is not an OOF fold-scale artifact.

Negative control: replacing clean-292 with five independently permuted vectors
turns the correction strongly negative (AUC about `0.9475`, roughly `-1.54e-2`
versus B1), so the measured gain depends on the learned clean-292 ordering rather
than on the segment weighting itself.

### Online result: OOF-to-public rejection

The dual candidate was submitted as ref **57827967** at
`2026-10-31 05:36:51 UTC`. Kaggle completed it with public **0.96210**, which is
`-1.5e-4` versus the current 0.96225 representative. This is a clear public
rejection despite the strong nested OOF and robustness checks.

| item | value |
| --- | --- |
| ref | **57827967** |
| status | `COMPLETE` |
| public | **0.96210** |
| delta vs B3 | **-1.5e-4** |
| md5 | `b8a5674e2abb2ecec7586332784627a9` |
| decision | rejected; do not select |

The whole clean-292 negative-correction family is now closed, including
`a03_negweak_seg_c40`, `a03_negweak_seg_c60`, and
`a03_dualneg_seg_a004_c060`. The simpler `c=0.60` fallback shares the same
causal direction and should not be spent on another submission.

### Loyal-only student: closed

A new XGB tail-student was trained on GPU using only the two large loyal
segments, for both real rows and pseudo-labelled test tails. All five folds
completed in about 38 seconds total.

| item | value |
| --- | ---: |
| covered OOF AUC | 0.9628681 |
| best correction over B1 | +9.9e-7 at strength 0.02 |
| strength 0.04 | -1.0e-5 |
| strength 0.06 | -3.6e-5 |

The best gain is far below the practical threshold and disappears at the next
step, so the specialized-student line is closed.

### New public artifact audit: XWC BoundedRank v8

The previously unscoped `dennis6886/xwc-s6e10-real225-boundedrank-v8` notebook
was found at 05:32 UTC and audited. Its artifact dataset contains:

| file | md5 |
| --- | --- |
| `original225.csv` | `f27a5e21d855dd930dab7d9fda87776c` |
| `failed220.csv` | `195d14661b7f92415a71e72159f6edf5` |
| `bounded_reverse_rank64.csv` | `03b43c3957cd2c3d6ec25e6c1064cd7b` |

The author reports official ref 57827342 at public `0.96225`, exactly the
baseline display score. The candidate has rank rho `0.99999985` with our a03
anchor, has no OOF, and changes only tie-group ordering using a known 0.96220
failed direction. It is redundant with the current public anchor and is
closed.

The XWC package also exposes a binned-pair Newton AUC correction. Its first
screen mixed probability and logit columns, so that result was discarded. With
the panel rebuilt in each member's native space, the narrow/wide recipes score
fold-0 AUC `0.9627811/0.9629936`, still below B1 at `0.9631716`.
Cross-fitted context group-slope recipes score `0.9629592/0.9629642` on the
same fold. Rank-local pairwise AUC correction scores `0.9629162/0.9629650`.
All four XWC meta mechanisms are closed before any five-fold or test run.

### Orthogonal weak residual: OOF valid, online duplicate

A true projection residual was tested as a response to the failed direct
negative blend:

```text
r = rank(clean292) - beta * rank(B1)
score = rank(B1) + c * r    (two loyal segments only)
```

OOF components were ranked within each fold. The `c=-0.60` to `-0.65` region is
an interior plateau; `c=-0.625` gives OOF `0.9630822`, 5/5 folds positive,
DeLong `z=6.34` versus B1 and `z=5.03` versus five-seed B3.

However, the generated test ranking has **rho `0.99998029` with the already
rejected dual-negative candidate**. Orthogonalizing against B1 removed most of
the correlated OOF direction but did not create a materially different online
perturbation. It is therefore closed without submission; another test would be
effectively a duplicate of the known public failure.

### Original-data teacher: no residual increment

The two stored original-data teachers have standalone AUC `0.9545033` and
`0.9548199`, with rank rho about `0.864` against B1. Direct rank blends were
tested from `-5%` to `+10%`; no dose improved B1, and the near-zero optimum was
still slightly negative. The existing stack has absorbed the useful
original-data prior, so this direction is closed.

A mixed numeric/categorical HNSW kNN teacher was also screened on 20,000 fold-0
rows. The best local setting (`k=30`) reached AUC `0.9497743`, below the stored
original-data XGB teacher at `0.9548199`, so nearest-original labels add no new
source of truth.

Kumo-large was also evaluated as an original-data teacher. Full 129,880-row
context exceeded 32GB during prediction, so a stratified 50,000-row context and
256/1024-row prediction chunks were used. After selecting the correct positive
class column, the 20,000-row teacher AUC was `0.9528106`, still below the XGB
teacher. TabPFN's original-data teacher was weaker again at `0.9522515`.

### Other closed fusion/training variants

| experiment | result | decision |
| --- | ---: | --- |
| 10-fold a03 student | student OOF `0.9609382`, but hedge only 8/10 folds positive | reject |
| middle-band pseudo-label student | standalone `0.9607802`; best B1 hedge `+2.3e-5` on 4/5 folds | reject |
| 5-model rank median/trimmed mean | `-0.0000497` to `-0.0001100` vs B3 | reject |
| percentile-normal segment offsets | nested mean `-1.05e-6`, 2/5 folds positive | reject |
| route target encoding added to XGB | fold0 `0.9608417` vs base `0.9609605` | reject |
| train+test PCA/KMeans manifold features | fold0 `0.9609421` vs base `0.9609605` | reject |
| route-group Rank-XGBoost | NDCG `0.9540271`, pairwise `0.9497078` | reject |

### Operational stress ratio: correct feature gain, insufficient strength

Delay-per-distance (`departure/arrival/total stress`, plus active-delay) was
tested as the one feature family absent from the stored 118-column matrix. In a
paired fold-0 A/B using identical XGB parameters, it raised AUC from
`0.9609605` to `0.9610624`.

Full five-fold GPU runs produced:

| member | OOF |
| --- | ---: |
| single stress XGB | 0.9608078 |
| five-seed stress bag | 0.9608976 |
| stress XGB blended negatively into B1 | +1.8e-5 to +2.4e-5 |
| a03 tail-student with stress | 0.9607907 |
| original a03 tail-student | 0.9607885 |

The feature effect is real at the single-model level, but too weak after the
large stack absorbs it; it does not improve the B3 hedge. Closed.

The provisional private-first portfolio returns to:

| role | candidate | rationale |
| --- | --- | --- |
| online representative | **B3 `a03_negstu_t05_dis01`** | user-confirmed strongest own asset; public 0.96225 |
| hedge | `famBag7_clean_conf` | OOF `0.9629817`; public 0.96193; rank rho with B3 `0.99053` |

The final Kaggle seat selection remains manual and must be rechecked at the
endgame.

### Segment-only hedge candidates

The earlier `src/a03_segment_hedge.py` candidates inject the enhanced hedge
only into the two loyal segments:

| candidate | hedge weight | rho vs a03 | md5 |
| --- | ---: | ---: | --- |
| `a03_seghedge005` | 0.5% | 0.99999982 | `a7c55b75b9754e4e707fda95eadba224` |
| `a03_seghedge010` | 1.0% | 0.99999929 | `242de45b8186ce2468365fcfd3b3c017` |
| `a03_seghedge020` | 2.0% | 0.99999717 | `9f8ef053632f96f8fe6f35ee9678a11f` |

The combined loyal segments improve over B1 in 5/5 OOF folds, but these
candidates are lower priority than the clean-292 negative correction because
they do not use the new, independently nested information source.

## Submission order after approval

1. Negative-weak `less03` was tested and rejected on tie position.
2. B1 `a03_hedge_dis01` was tested.
3. B3 `a03_negstu_t05_dis01` was tested and became the team representative,
   confirming it is stronger than B1 and Bmix online.
4. Bmix `a03_condstu_top40_dis01` was tested but did not replace B3.
5. `a03_negstu5_dis01` was prepared as the lower-noise B3 stability upgrade.
6. `a03_dualneg_seg_a004_c060` was tested as ref 57827967 and rejected at
   public 0.96210. Do not submit the correlated `a03_negweak_seg_c60` fallback.
7. Return to B3 and require a structurally different signal before another
   candidate is proposed.

## Kill criteria

- Negative direction below 0.96223: intensity is over-stepped; stop increasing
  `c`.
- Hedge at 5% loses more than one display step from the current anchor: fall
  back to 2%.
- No candidate has independent OOF. All final portfolios must retain at least
  one OOF-backed seat.
- Do not increase the selected clean-292 dose above `c=0.60`: OOF rolls over
  by `c=0.80` and turns clearly negative near `c=1.0`.
- Any future candidate correlated at rho > 0.99 with the rejected dual line is
  closed by default; a new mechanism or information source is required.
