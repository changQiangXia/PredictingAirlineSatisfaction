# Data directory

Competition data is intentionally excluded from Git.

Required local files:

```text
input/train.csv
input/test.csv
input/sample_submission.csv
input/train_folds.csv
external/original/train.csv
external/original/test.csv
```

Public OOF/test artifacts and trained-model outputs should also stay outside Git. Preserve their
source, fold hash, model card and SHA-256 checksum in a local manifest.
