# Duplicate resolution v1.1

Resolution of the one confirmed cross-split duplicate found by the final pre-training audit.

## Decision

* **Kept:** `ISIC_0027027` - split `test`, lesion `HAM_0007604`, label `BKL`.
* **Removed:** `ISIC_0029036` - split `validation`, lesion `HAM_0000955`, label `BKL`.
* The surviving record was **not** moved to another split.

## Why this record is canonical

Of the two records of the same photograph, keep the one that preserves more of the original capture. Measured on the decoded content: 5 of 7 information criteria favour ISIC_0027027 (distinct colours 16657 vs 16305; chroma spread 25.89 vs 20.41; re-encode at identical settings 195622 vs 189606 bytes). The rigid '3Gen' watermark landmark (scale 0.986) and the radially averaged power spectrum (scale 0.994) show the two frames share one field of view, so neither is a zoom of the other and the decision rests on encoding fidelity, not on cropping. ISIC_0027027 also appears earlier in 5 of the 6 source-dataset orderings.

## Manifests

* Original (immutable evidence): `reports\dataset_inspection\master_dataset_manifest_split.csv` - SHA-256 `4b18d47d3d5c57802617cade1e2ad1665d4f456776c59248f49d41f01f8f4732`, 21220 rows.
* Corrected: `reports\dataset_inspection\master_dataset_manifest_split_v1.1.csv` - SHA-256 `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2`, 21219 rows.

## Class counts per split (after the correction)

| Split | MEL | NV | BCC | AKIEC | BKL | DF | VASC | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 2873 | 7650 | 2406 | 230 | 1519 | 151 | 195 | 15024 |
| validation | 551 | 1585 | 480 | 56 | 328 | 47 | 30 | 3077 |
| test | 537 | 1664 | 430 | 41 | 377 | 41 | 28 | 3118 |

## Integrity checks

| Check | Result |
| --- | --- |
| `no_group_spans_two_splits` | PASS |
| `no_sha256_spans_two_splits` | PASS |
| `no_repeated_sha256_within_a_split` | PASS |
| `row_count_removed_exactly_one` | PASS |
| `class_order_preserved` | PASS |
| `labels_untouched` | PASS |
| `splits_untouched_for_survivors` | PASS |
| `patient_ids_not_invented` | PASS |

## Notes

* The source manifest was not modified; its SHA-256 is recorded above.
* No labels, taxonomy, class mapping or inclusion policy were changed.
* patient_id remains empty for every row: no patient identifier was available in the source data and none was invented.
* The surviving record was not moved to another split.
