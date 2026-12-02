# Why 0.96225 is high, and the next skill-derived tricks

Snapshot: **2026-10-31**  
Competition: `playground-series-s6e10`  
Current online representative: B3 `a03_negstu_t05_dis01.csv`

## 1. Why 0.96225 is high

The score is high because four separate effects are being mistaken for one:

| layer | evidence | interpretation |
| --- | --- | --- |
| Route-aware foundation | `Flight Distance` behaves as a route ID; public measurements report roughly `+0.002` AUC from route statistics | This is the largest genuine tabular signal |
| Multi-family frontier | TFMs, RealMLP, XGB/LGBM/CatBoost and original-data teachers push honest public OOF toward `0.9621–0.9624` | 225 is near the public OOF ceiling |
| Public OOF ecosystem | A newcomer reports roughly `+0.0015` from a verified public stack and another `+0.0004` from rank averaging public builds | Public artifacts explain most of the jump over a single-model baseline |
| Public-LB residual selection | T3 was `0.96223`; a03 applies `1.75*(MNC3-MPC)` and reaches `0.96225` | The final two ticks are public-split selection, not a new model class |

The displayed 225 is a crowded plateau:

- In the current top 200, **23 teams are above 0.96225** and **43 teams are exactly at 0.96225**.
- 122 of the top 200 are at or above `0.96220`.
- B3 and a03 differ by test rank rho `0.99999742`; their public noise 2-SD is only `3.9e-6`.
- a03 differs from T3 at rho `0.99957913`; the public noise 2-SD is `4.92e-5`, larger than the displayed `2e-5` improvement from T3 to a03.

Therefore `0.96223 -> 0.96225` is not strong evidence of a better model. It is
one plausible net rank-flip outcome inside public-LB noise. B3 remains useful
because it keeps a small disagreement-gated, OOF-backed correction and was
confirmed stronger within the displayed tie.

The top public scores (`0.9645–0.9647`) are outside the best public-OOF
consensus and substantially exceed the expected noise of nearly identical
submissions. Top authors have explicitly described probing. The gap to them is
mostly public-split adaptation, not a missing `0.002` model.

## 2. What this means

- The useful part of 225 is the route-aware, multi-family OOF foundation.
- The fragile part is the final public-LB-selected rank direction.
- Another generic blend has low expected value. A new candidate needs either:
  - an independent information source, or
  - a differently structured correction that is stable across folds and
    produces a meaningfully different online ranking.
- A candidate with test rho above `0.9999` against a rejected probe is not a
  useful new experiment.

## 3. Skill-derived tricks not yet fully exhausted

### Trick A: teacher-conflict label denoising

Mechanism: samples that are extreme according to a strong teacher but carry the
opposite real label are candidates for synthetic label noise. Downweighting
them should reduce overfitting without hard relabeling the entire dataset.

Skill evidence:

- `playground-series-s5e8`: the winner reports a flip/relabel trick worth about
  `+1e-5` public and `+3e-5` private.
- `tabular-playground-series-nov-2021`: relabeling the top 5% suspected-label
  errors followed by 5% pseudo-label retraining improved the winner.

Local diagnostic:

- Top 1% B3 predictions: `0.5002%` real-label conflicts.
- Bottom 1%: `1.1149%` real-label conflicts.
- A plain XGB with 5% teacher-conflict downweighting improved fold 0 from
  `0.9609605` to `0.9611373`, and 5-fold OOF to `0.9610029`.
- That weak member did not improve B3 directly, but the result proves that the
  noise filter changes learned structure.

Next experiment:

- Apply 5% conflict downweighting inside the existing a03 tail-student.
- Fit five student seeds.
- Keep only if student OOF improves and the resulting B3 hedge has at least
  `+5e-6` OOF gain with 5/5 folds and 4/5 seeds positive.

### Trick B: noise-contrastive auxiliary class

Mechanism: teach a model not only `satisfied/not satisfied`, but also to
separate real-original rows from synthetic rows. The synthetic-process
difference becomes an auxiliary class/embedding, which can avoid fitting
generator artifacts as target signal.

Skill evidence:

- `playground-series-s4e3`: Noise Contrastive XGB added a noise class and was
  part of the winning solution.

Experiment:

- Train a three-class XGB/CatBoost on `negative`, `positive`, and
  `original-source`.
- Use only the two target-class probabilities or the learned representation as
  a member; never predict the source class at test time.
- Kill if five-fold target AUC is below `0.9600`, or if no blend dose improves
  B3 in 5/5 folds.

### Trick C: family-subset Ridge rather than one all-member stack

Mechanism: correlated member variants dominate one large stack. Sample several
structured feature/model subsets, fit low-capacity Ridge/LR on each, then
average the resulting rank surfaces.

Skill evidence:

- `playground-series-s6e2`: the winner used roughly 150 OOFs, multiple pattern
  subsets, repeated Ridge fits and simple averaging; the highest raw CV was
  deliberately not selected.
- `playground-series-s5e8`: family diversity mattered more than additional
  same-family variants.

Experiment:

- Build 8–12 subsets over strong TFM, RealMLP, tree and external-teacher
  families.
- Fit C=0.003–0.03 Ridge/logistic on each subset with the same folds.
- Average ranks and require leave-one-subset-out stability.
- Kill if pooled OOF `<0.9630`, fewer than 5/5 folds improve, or second fold
  seed reverses the sign.

### Trick D: two-split, all-fold hill climbing

Mechanism: ordinary hill climbing overfits one OOF split. Fit weights on split
A, replay on split B, then reverse; accept only members selected by both.

Skill evidence:

- `playground-series-s3e24`: fourth place used 25 OOFs, selected seven, and
  required gains in all folds plus a second fold split.
- `playground-series-s3e23`: CV-only hill climbing was the stable recipe in an
  AUC competition.

Experiment:

- Candidate pool limited to 10 deduplicated vectors.
- Nonnegative and bounded negative weights.
- Require 5/5 gains on both fold seeds and leave-one-source-out stability.
- Kill on any split sign reversal or improvement below `5e-6`.

### Trick E: soft teacher distillation, not hard test labels

Mechanism: use anchor probabilities as smooth targets and train a student with
MSE/soft cross-entropy. This transfers relative ordering without forcing noisy
hard labels, then the student is used as a residual member.

Skill evidence:

- `playground-series-s5e8`: distillation/flip and teacher-based members were
  useful near the ensemble ceiling.
- `playground-series-s5e3`: external data worked better as a teacher/column
  than as blindly appended rows.

Experiment:

- Train XGBoost/CatBoost/RealMLP with soft targets from B3 and disagreement
  weights.
- Keep test pseudo-labels fold-honest; never fit on the validation fold.
- Kill if the student does not remain at least `0.9605` OOF or fails to add
  `5e-6` to the B3 hedge.

### Trick F: strict public-anchor consensus

Mechanism: replace one public anchor with a leave-one-source-out consensus of
independent public builds. This does not create new target signal, but reduces
the chance that one probing direction dominates.

Skill evidence:

- The current public discussion shows the 0.9622 band contains 43 teams at the
  same score and explicitly warns that public micro-gaps are noisy.
- Playground shake-up cases favor CV-backed conservative candidates over a
  single public optimum.

Experiment:

- Use 3–5 anchors with known scores at least `0.96218`.
- Robust median/trimmed rank mean; drop any anchor whose removal changes the
  consensus rank rho by more than `1e-5`.
- Blend 90–95% with the OOF fortress, not with another probe.
- Kill if the resulting vector is `rho>0.9999` with an existing submission or
  cannot retain a known 225-level anchor.

## 4. Skill tricks that are not applicable or already closed here

| trick | reason |
| --- | --- |
| Duplicate-row inversion | only 4 exact train/test matches; insufficient coverage |
| Target value snapping | ROC AUC is rank-based; global snapping is a monotone no-op |
| Global isotonic calibration | AUC is invariant to global monotone transforms |
| Cluster/manifold feature expansion | PCA/KMeans fold-0 AUC fell below baseline |
| Route-group Rank-XGBoost | NDCG/pairwise AUC far below B3 |
| Direct pairwise meta correction | XWC moment/rank-local variants failed their fold screens |
| Append original rows | repeated experiments show teacher/prior columns are better |

## 5. Recommended order

1. **Trick A inside the existing tail-student** — cheapest and already has a
   positive standalone signal.
2. **Trick C family-subset Ridge** — likely the next best use of the existing
   OOF library if done with family grouping and leave-one-subset-out.
3. **Trick F anchor consensus** — use only as private-risk control, not as a
   claim of new signal.
4. **Trick E soft teacher student** — GPU-heavy but mechanistically different.
5. **Trick B noise-contrastive class** — highest implementation cost; only if
   A–D fail.
6. **Trick D second-split hill climb** — use as the final acceptance harness
   for any surviving blend.

## 6. Decision rule for the next submission

No submission should be requested unless it has:

- at least `+5e-6` incremental OOF over B3;
- 5/5 fold gains on the primary split;
- 4/5 positive gains on a second meta-fold split or seeds;
- bootstrap CI lower bound above zero for the candidate-vs-B3 delta;
- test rank rho below `0.9999` against both rejected 220 and global-student
  directions;
- an expected public signal larger than `2 * 0.0012 * sqrt(1-rho)`.
