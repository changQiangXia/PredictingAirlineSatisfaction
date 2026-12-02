# Candidate: a03 global student residual

Snapshot: **2026-10-31**  
Status: **submitted and rejected**  
Submission ref: **57829258**

## Formula

```text
rank(a03) + 0.105 * (rank(a03) - rank(student_seedavg5))
```

This is the direct anchor mapping of the strongest OOF student hedge:

```text
rank(B1) + 0.105 * (rank(B1) - rank(student_seedavg5))
```

Unlike B3, the correction is not restricted to low-disagreement rows or capped
at a 3% hedge weight.

## Candidate

| item | value |
| --- | --- |
| file | `submissions/a03_student_global_p105.csv` |
| md5 | `351f606e954bc96733205d6199614204` |
| affected rows | 299,844 |
| mean absolute rank shift | 1,483.6 |
| p95 absolute rank shift | 4,228.4 |
| format guard | PASS |

Dose alternatives:

| candidate | c | OOF proxy | rho vs B3 |
| --- | ---: | ---: | ---: |
| `a03_student_global_p050` | 0.050 | 0.9629995 | 0.999936 |
| `a03_student_global_p075` | 0.075 | 0.9630045 | 0.999859 |
| **`a03_student_global_p105`** | **0.105** | **0.9630065** | **0.999709** |

## Validation

- Fold-normalized OOF: **0.96300651**
- Gain over B1: **+2.54e-5**
- Per-fold gains: `[+2.05e-5, +4.78e-5, +2.20e-6, +4.81e-5, +4.80e-6]`
- Folds positive: **5/5**
- Paired DeLong versus B1: **z=3.91**
- Full-OOF bootstrap gain: `+2.48e-5`, 95% CI
  `[+1.38e-5, +3.59e-5]`, P(better)=1.000
- Public-sized 60k bootstrap: `+2.29e-5`, 95% CI
  `[-2.85e-5, +6.28e-5]`, P(better)=0.833

## Diversity

| reference | test rank rho |
| --- | ---: |
| B1 | 0.99970595 |
| B3 | 0.99970930 |
| rejected dual-negative candidate | 0.99863427 |
| `famBag7_clean_conf` | 0.98841461 |
| a03 | 0.99972656 |

The candidate is not a duplicate of the rejected clean-292 direction. It is,
however, a different dose/gating of the same seed-bag student information that
already contributes to B3.

## Decision

Performance-first next probe. The expected public gain is not strong enough
to guarantee a leaderboard tick, so B3 remains the online representative until
this file is explicitly approved, submitted, and observed at or above
`0.96225`.

### Online outcome

Submitted `2026-10-31 06:25:26 UTC`. Kaggle completed the file with public
**0.96221**, one display tick below B3. The global-residual formulation is
rejected; B3 remains the representative.

Candidate `a03_student_global_p075` is closed with the full-strength version;
it shares the rejected causal direction.

## Kill criteria

- Public below `0.96225`: **triggered at 0.96221**; reject the
  global-residual formulation.
- Public at `0.96225` with worse within-tie ordering than B3: retain B3.
- Do not increase `c` above 0.11; OOF is flat by 0.11 and starts losing
  positive folds beyond 0.115.
