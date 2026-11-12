# Internal holdout (decision B8)

**This is an INTERNAL HOLDOUT.  It is NOT external validation and it is NOT
patient-independent.**  No patient identifiers exist in this dataset; the
grouping is by **lesion**.

| Property | Value |
| --- | --- |
| Artifact | `internal_holdout_v1.csv` |
| Artifact SHA-256 | `33dc4c41ce1d1bfa6d31c9a0e8d6b987dd01cf99778d4d0e3d7d5bd980e47bf5` |
| Source manifest | `master_dataset_manifest_split_v1.1.csv` |
| Source manifest SHA-256 | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` |
| Derived from | the `train` partition only |
| Rows | 2254 holdout / 15024 source |
| Seed | 20261109 |
| Grouping | `split_group_id` (lesion) |

## Rules of use

* The audited manifest is **not** modified by this artifact.
* The holdout is **reserved for the single final evaluation** of the frozen
  model.
* It must **not** be used for model selection, hyper-parameter search,
  threshold tuning, early stopping or any other decision that changes the
  model.  Doing so turns it into a second development split.
* It must **not** be inspected while the model is still being developed.
* The V1/V2/V3 test results are **exposed development results** and must be
  labelled as such wherever they appear.

## Class distribution

| Class | Count | % |
| --- | ---: | ---: |
| AKIEC | 35 | 1.55 |
| BCC | 360 | 15.97 |
| BKL | 228 | 10.12 |
| DF | 23 | 1.02 |
| MEL | 432 | 19.17 |
| NV | 1147 | 50.89 |
| VASC | 29 | 1.29 |
