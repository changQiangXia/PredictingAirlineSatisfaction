# Ten-seed private hedge candidate

Snapshot: **2026-10-31T08:01Z**  
Competition: `playground-series-s6e10`  
No submission was made during this experiment.

## Current leaderboard

- B3 `a03_negstu_t05_dis01.csv`, ref `57826387`, public `0.96225`.
- Public rank: **31 / 3657**, about **top 0.85%**.
- Top-four-percent cutoff corresponds to public rank 146.
- Today's submission history still shows six complete scored submissions and one
  rejected extension attempt; no additional slot was consumed by this work.

## New candidate

`submissions/fam_clean_negstu_s10.csv`

Formula:

```text
rank(famBag7_clean_conf)
  + 0.10 * (
      rank(famBag7_clean_conf)
      - rank(a03_tail_s05_w05_seedavg10)
    )
```

The student bag has ten seeds:

```text
42, 142, 242, 342, 442, 542, 642, 742, 842, 942
```

Each seed is cross-fitted on the standard five folds. OOF components are ranked
inside each validation fold before bagging; test predictions are rank-averaged
across the ten complete seed vectors.

### Validation

| metric | result |
| --- | ---: |
| student bag OOF | **0.9609148** |
| candidate fold-mean OOF | **0.96300647** |
| delta vs B1 `famBag7_clean_conf` | **+2.55e-5** |
| folds positive vs B1 | **5/5** |
| paired full-OOF bootstrap | **+2.52e-5**, 95% CI `[+1.28e-5,+3.63e-5]` |
| 60k-row public-sized bootstrap | `[-1.19e-5,+6.92e-5]`, P(better)=0.883 |
| delta vs single-seed B3 proxy | +1.83e-6, only 3/5 folds |
| test rank rho vs B3 | **0.990303** |
| mean absolute test-rank displacement vs B3 | about **8,142 positions** |

The correct interpretation is therefore:

- This is a **stronger and lower-variance B1/private hedge**.
- It is not evidence that it beats B3 on the public-oriented performance lane.
- The B1-vs-s10 gain is statistically strong; the B3-vs-s10 gain is not.

Artifacts:

- candidate: `submissions/fam_clean_negstu_s10.csv`
- MD5: `1bfc21841fc84562aa298bfd04ef4243`
- OOF: `oof/fam_clean_negstu_s10_oof.csv`
- student bag: `submissions/a03_tail_s05_w05_seedavg10.csv`
- student-bag OOF: `oof/a03_tail_s05_w05_seedavg10_oof.csv`
- format guard: **PASS**
- columns: `id,satisfaction`
- rows: `299844`
- IDs: exact match to sample submission, same order
- predictions: finite, in `[0,1]`, all unique

The a03-gated form is archived as
`submissions/a03_negstu_s10_dis01.csv` (MD5
`3e1678d1514871aed779ba83a3e70c07`) but is not recommended as a new performance
seat: its test rank rho to B3 is `0.99999874`, so the update is mostly variance
reduction rather than a distinct model.

## Recommended portfolio

| role | candidate | reason |
| --- | --- | --- |
| performance | B3 `a03_negstu_t05_dis01.csv` | public `0.96225`; rank 31/3657; current confirmed representative |
| private hedge | **`fam_clean_negstu_s10.csv`** | 5/5 OOF gains over B1; positive bootstrap CI; rho 0.9903 to B3 |

This replaces `famBag7_clean_conf` as the provisional hedge recommendation
because the ten-seed student adds a statistically supported OOF improvement and
lowers seed-specific test noise. Final seat selection remains manual.

### Submitted result

The user explicitly approved this candidate, and it was submitted at
`2026-10-31T08:05:11.677Z`:

| item | value |
| --- | ---: |
| ref | **57832146** |
| status | **COMPLETE** |
| public score | **0.96193** |
| team representative after processing | B3, `0.96225` |
| current team rank | **31 / 3657** |
| quota after submission | **7/10 used, 3 remaining** |

The public score tied the previous `famBag7_clean_conf` hedge at `0.96193`.
This is consistent with the tiny test-rank change expected from replacing five
student seeds by ten. It did not replace B3, but it remains the preferred
private hedge because its B1 improvement has stronger OOF and seed-stability
evidence.

## Negative experiments closed in the same audit

1. **Four-class original/source model**: fold-0 OOF only `0.95793–0.95803`.
2. **Three-class noise-contrastive model**: fold-0 OOF `0.95883–0.95903`.
3. **Original-neighbour retrieval** via HNSW: k25 OOF `0.95012`; adding its
   direction to B1 changed full OOF by less than `7e-7`.
4. **Ridge over eight weak directions**: nested OOF `0.96230`, 0/5 folds over
   B3; global residual shift dominated the weak signal.
5. **Seven-fold student**: standalone OOF `0.960924`, but its B1 correction was
   worse than B3 in 3/5 held-out folds.
6. **Route-within percentile post-processing**: selected alpha was zero in every
   fold; no gain.
7. **s10 + high-disagreement two-direction correction**: full-OOF optimum
   `+2.60e-5` over B1, but nested held-out gain over B3 only `+2.56e-7`, 3/5
   folds. Closed.

No further member should be admitted to the private hedge unless it passes the
same paired-CV and format gates.
