# Candidate: famBag7_clean_conf

**Created:** 2026-10-31 02:31 CST (2026-10-30 18:31 UTC)  
**Status:** Submitted; ref **57814238**, public **0.96193**, state `COMPLETE`.

## Mechanism

`famBag7` is the strongest converged in-house family soup by OOF, but its
central predictions still contain ranking ambiguity. The clean 247-member
stack is weaker globally, highly independent from the in-house family mix, and
can denoise the central region. A one-parameter confidence gate keeps
`famBag7` in the tails and gives the clean stack a larger share near 0.5:

```text
fam       = percentile_rank(famBag7)
clean     = percentile_rank(clean_247_stack)
centrality = abs(2 * fam - 1) - 0.5
clean_w   = clip(0.20 - 0.70 * centrality, 0, 0.75)
final     = (1 - clean_w) * fam + clean_w * clean
```

The clean member uses its exact published OOF/test pair
(`stack_oof.npy` / `stack_test.npy`), not a proxy OOF paired with another test
vector.

## Validation

| item | value |
| --- | ---: |
| `famBag7` fold-mean OOF | 0.96292499 |
| clean 247 fold-mean OOF | 0.96242457 |
| candidate fold-mean OOF | **0.96298172** |
| candidate pooled OOF | 0.96298093 |
| mean paired gain | **+5.6728e-5** |
| paired gain SE | 7.1967e-6 |
| folds improved | **5 / 5** |
| paired DeLong | **z = +4.35** |

Cross-fitted parameter selection used the training folds only. Across five
outer meta-fold seeds, gain stayed in the range `+5.28e-5` to `+5.53e-5`;
all folds improved on four seeds and 4/5 improved on the fifth. Selected gate
values clustered between `-0.60` and `-0.80`.

The two-parameter disagreement + confidence grid reached a slightly higher raw
OOF, but was not retained: most of the gain came from the confidence axis and
the additional parameter began selecting grid boundaries. Keeping one gate is
the lower-overfitting choice.

## Artifact

| item | path / value |
| --- | --- |
| submission | `submissions/famBag7_clean_conf.csv` |
| OOF | `oof/famBag7_clean_conf_oof.csv` |
| metadata | `logs/famBag7_clean_conf.json` |
| builder | `src/fam_clean_conf_gate.py` |
| md5 | `9e49714ee1afdb8f10b31d8724688239` |

Format checks pass: 299,844 rows, exact ID order, finite predictions in
`[0, 1]`.

## Risk

- No online score exists yet; this candidate is selected by OOF and should not
  be treated as a public-LB upgrade.
- Test rank correlation is `0.999748` to famBag7, `0.995833` to the clean file,
  and `0.991480` to R1. It is a genuine but low-amplitude hedge.
- All base OOFs originate from competition folds; the seed-42 cross-fit is the
  primary evidence because it matches the shared base split. Other seed results
  are confirmation, not independent labels.
