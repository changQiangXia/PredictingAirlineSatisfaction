# Public-area scan and XR residual candidate

Snapshot: **2026-10-31T21:33Z**  
Competition: `playground-series-s6e10`  
Submission window at scan time: still open (deadline 23:59Z)

## Public area

The latest post-07:00Z scan found:

- New discussion `754514`: the main useful point was tie-breaking rank sums with
  continuous raw scores. Local audit found only `+2.7e-9` OOF from tie-breaking,
  so this was not a viable improvement.
- `xiffly/s6e10-112-stack-oof-with-log-regression`: actual kernel score
  `0.96164`; its 112-member OOF package is useful as a source of individual
  members.
- `dennis6886/xwc-s6e10-v11-masked-signal`: actual kernel score `0.96225`;
  its packaged V11 is a V10/fallback wrapper with no clean training OOF, so it
  was not accepted as a new signal.
- `goutamsharma12/v6-aerorank-ultra-0-9635-grandmaster-solution`: actual score
  only `0.96041`.
- `zahidkola/lgbm-math-optimized-0-96`: actual score `0.95847`.
- `alipakzad/route-geometry-xgboost` and `saifaallah/pas-submission` had no
  verified kernel score and were not used as evidence.

## New signal

The Xiffly OOF package contains
`combo_p24_realmlp_v4fa_s42` (OOF AUC `0.961185`, rho with B1 `0.9764`).
It is only a weak member by itself, but provides a complementary direction.

The tested two-direction score is:

```text
rank(B1)
  + 0.07 * (rank(B1) - rank(a03_tail_s05_w05_seedavg10))
  + 0.09 * (rank(B1) - rank(xiffly_realmlp_v4fa_s42))
```

where `B1 = famBag7_clean_conf`.

### Pure OOF result

| metric | value |
| --- | ---: |
| pooled OOF AUC | **0.96301742** |
| B3 proxy OOF | 0.96300524 |
| mean fold delta vs B3 | **+1.218e-5** |
| folds positive vs B3 | **5/5** |
| full-size paired bootstrap | **+1.31e-5**, 95% CI `[+3.7e-6,+2.24e-5]` |
| paired DeLong vs B3 | **z=2.52**, A better |
| paired DeLong vs s10 hedge | **z=2.43**, A better |
| delta vs s10 hedge | **+1.10e-5**, 5/5 folds |
| test rho vs B3 | **0.989888** |

The nested leave-one-fold search was `+8.74e-6` mean, 4/5 folds; the fixed final
weights were then evaluated as 5/5. The fixed weights are retained, but the
public-sized bootstrap remains `[-2.18e-5,+4.85e-5]`, so a one-run public probe
cannot prove a real public gain.

### Candidate files

| role | file | MD5 | status |
| --- | --- | --- | --- |
| pure private hedge | `submissions/fam_combo_xr_a007_c009.csv` | `126f0d3acb0713c3bc5738e4ad7f0827` | prepared, PASS |
| a03 disagreement-gated | `submissions/a03_xr_combo_a007_c009_dis01.csv` | `39ed2322b32812e351fc023785e57fb1` | prepared, PASS |
| a03 direct residual | `submissions/a03_xr_direct_a007_c009.csv` | `4963bce67ad0145c9859eeeafb2f77c0` | prepared, PASS |

The direct a03 candidate has test rho `0.999692` to B3; the gated candidate has
rho `0.999705`. The pure hedge has rho `0.990109` to B3 and is the distinct
private-risk alternative.

## Decision

Keep B3 as the confirmed online performance representative until an approved
submission proves otherwise. The new pure candidate is the preferred unscored
private hedge upgrade; the direct/gated a03 candidates are public-oriented
challengers, not yet validated online.

No submission was made in this scan.

## Submitted online check

The direct candidate was submitted after explicit user approval:

| item | value |
| --- | ---: |
| ref | **57851117** |
| status | **COMPLETE** |
| public score | **0.96224** |
| B3 public | 0.96225 |
| delta | **-1.0e-5** |

The direct residual was rejected on this public slice and did not replace B3.
This is one more example of the OOF-improving direction failing to clear the
public display threshold. The higher-OOF evidence did not transfer to this
particular public subset.

## Family-median refinement

The raw member average was too noisy. I instead fold-ranked all 11 Xiffly
RealMLP members and took their per-row median direction before applying a
small residual dose.

```text
rank(B1)
  + 0.07 * (rank(B1) - rank(a03_tail_s05_w05_seedavg10))
  + 0.14 * (rank(B1) - rank(xiffly_realmlp_family_median))
```

| metric | value |
| --- | ---: |
| pooled OOF AUC | **0.96302962** |
| mean fold delta vs B3 | **+2.438e-5** |
| folds positive vs B3 | **5/5** |
| full-size paired bootstrap | **+2.54e-5**, 95% CI `[+1.31e-5,+3.83e-5]` |
| paired DeLong vs B3 | **z=3.55** |
| test rho vs B3 | **0.989545** |
| nested selected-weight audit | **+2.18e-5**, 4/5 folds |

This is a materially stronger candidate than the single-member XR version.

| role | file | MD5 |
| --- | --- | --- |
| pure private hedge | `submissions/fam_combo_xr_fam_a007_c014.csv` | `4a8c9c1c1a3982b1c5b9fe7b099dd93f` |
| a03 direct | `submissions/a03_xr_fam_direct_a007_c014.csv` | `66c7e3d673fb3b92922d5bf0676c7273` |
| a03 gated | `submissions/a03_xr_fam_dis01.csv` | `eb5afb1ea62cb6f8fbba9cae7e701eb2` |

All three pass the format guard. None has been submitted.

## Three-family residual refinement

Adding the robust GBDT family median to the RealMLP family median produced the
strongest OOF candidate in this scan:

```text
rank(B1)
  + 0.04 * (rank(B1) - rank(a03_tail_s05_w05_seedavg10))
  + 0.12 * (rank(B1) - rank(xiffly_realmlp_family_median))
  + 0.08 * (rank(B1) - rank(xiffly_gbdt_family_median))
```

| metric | value |
| --- | ---: |
| pooled OOF AUC | **0.96303316** |
| mean fold delta vs B3 | **+2.792e-5** |
| folds positive vs B3 | **5/5** |
| full-size paired bootstrap | **+2.91e-5**, 95% CI `[+1.30e-5,+4.21e-5]` |
| paired DeLong vs B3 | **z=3.72** |
| nested coarse weight search | **5/5 folds positive**, mean `+2.44e-5` |
| test rho vs B3, direct version | **0.999521** |
| test rho vs B3, pure hedge | **0.990722** |

Artifacts:

- pure hedge: `submissions/fam_combo_xr_fam3_a004_c012_d008.csv`
  (MD5 `113a3d8f8076738c58052b2b5ed58f7c`)
- direct a03: `submissions/a03_xr_fam3_direct_a004_c012_d008.csv`
  (MD5 `4b1983a329ef81e84609526297c4bcbc`)

Both pass the format guard. The direct version changes about 1,861 mean test rank
positions versus B3, so it is a measurable challenger rather than a near-duplicate.

### Family-median direct submission

After explicit user approval, the family-median direct candidate was submitted:

| item | value |
| --- | ---: |
| ref | **57851359** |
| status | **COMPLETE** |
| public score | **0.96223** |
| B3 public | 0.96225 |
| delta | **-2.0e-5** |

The candidate was rejected and did not replace B3. This confirms that the
family-median OOF gain of `+2.44e-5` did not transfer to the public split in
this formulation.

### Family-3 direct submission

The final approved probe was submitted after the three-family residual audit:

| item | value |
| --- | ---: |
| ref | **57851544** |
| status | **COMPLETE** |
| public score | **0.96223** |
| B3 public | 0.96225 |
| delta | **-2.0e-5** |

It was rejected and did not replace B3. The OOF gain of `+2.79e-5` again failed
to transfer to the public slice, so B3 remains the confirmed representative.
