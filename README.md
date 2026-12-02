# Predicting Airline Satisfaction

Reproducible code and post-competition research for Kaggle Playground Series S6E10.

## Final result

| Metric | Value |
| --- | ---: |
| Public AUC | 0.96225 |
| Public rank | 43 / 3735 |
| Private AUC | 0.96212 |
| Private rank | 1035 / 3735 |
| Best account private submission | `clean247_096188.csv`, 0.96237 |

The large public/private reversal is analyzed in the final report:

- [Final review](docs/S6E10_TOP_SOLUTIONS_FINAL_REVIEW_2026_12_03.md)
- [Final private leaderboard](docs/final_private_leaderboard.csv)
- [Joined public/private leaderboard](docs/leaderboard_public_private_merged.csv)

## What this repository contains

- `src/`: training, feature engineering, stacking, validation and submission scripts.
- `configs/`: persisted final-selection decisions and candidate metadata.
- `reports/`: competition card, experiment ledger and lessons.
- `docs/`: focused audits and the final public-solution review.
- `data/README.md`: expected input layout and data exclusions.

The primary Python entry points use `s6e10_common.C.ROOT`, resolved from the repository
location. Several historical helper scripts under `src/` contain AutoDL-specific interpreter,
workspace or credential-file paths. Use the portable Python modules or adapt those wrappers for a
new host.

The main post-mortem conclusion is that class-conditional generative models were the decisive
model family. The strongest public solutions modeled `P(features | label)` or the joint
`P(features, label)`. Logistic stacks built only from public OOF pairs converged around
`0.9623–0.9625` private AUC.

## Environment

The working environment used Python 3.12 with:

- NumPy, pandas, SciPy, scikit-learn
- XGBoost, LightGBM, CatBoost
- PyTorch
- TabPFN, PyTabKit, RepLeafGBM
- Optuna, FAISS

Install the core dependencies with:

```bash
python -m pip install -r requirements.txt
```

CUDA packages are hardware-specific. Install the matching PyTorch and optional RAPIDS packages
for the target machine.

## Expected data layout

Competition files are excluded from Git:

```text
input/
  train.csv
  test.csv
  sample_submission.csv
  train_folds.csv
external/
  original/
    train.csv
    test.csv
```

Place the files in this layout before running scripts. Public OOF/test artifacts are referenced by
the original scripts and are excluded from this repository.

## Validation principles

- Freeze folds before model comparison.
- Store OOF and test predictions as a pair.
- Fit target encoders and pseudo-label teachers inside the relevant training scope.
- Compare fold means, fold signs and paired bootstrap intervals.
- Use nested selection for blend weights and stack regularization.
- Select final seats with CV and diversity, not public micro-differences.

## Public sources

The final report links the original Kaggle write-ups, notebooks and datasets. Their full text is
kept out of this repository; the report contains summaries, numeric results and source links.

## Data notice

No Kaggle competition data, submission files, model weights, credentials or private API tokens
are committed to this repository.

## License

No license has been declared. Add one before redistributing or accepting external contributions.
