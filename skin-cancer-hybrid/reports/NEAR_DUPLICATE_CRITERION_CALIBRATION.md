# Near-duplicate criterion - calibration and validation

Generated 2026-11-07T13:25:49+00:00.

## The criterion

Dense flat-fielded patch matching.  Each image is centre-cropped, resized to 192x192, illumination-flattened (sigma 15.0) and cut into 32px patches with stride 16.  Every patch of A is matched against the whole of B by normalised cross correlation.

The discriminator is the **location consistency**: the fraction of patches whose best match lies within 4.0 px of the consensus displacement.  A pair is a near-duplicate when location consistency >= 0.8 **and** the median patch NCC >= 0.8.

## Control population

* 9 positive controls (human-labelled DUPLICATE)
* 70 negative controls (human-labelled DIFFERENT), of which 36 are same-class

## Separation of the two classes

| Class | location consistency min | median | max |
| --- | ---: | ---: | ---: |
| DUPLICATE | 0.876 | 1.0 | 1.0 |
| DIFFERENT | 0.0083 | 0.4711 | 0.7273 |

## Confusion matrix on the control population

| Criterion | tp | fp | tn | fn | precision | recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense flat-fielded patch matching (new) | 9 | 0 | 70 | 0 | 1.0 | 1.0 | 1.0 |
| 256-bit dHash, Hamming <= 4 (legacy) | 8 | 0 | 70 | 1 | 1.0 | 0.8889 | 0.9412 |

## False positives (new criterion)

None.

## False negatives (new criterion)

None.

## The confirmed cross-split duplicate

* pair: `ISIC_0027027|ISIC_0029036` (test vs validation, labels BKL/BKL)
* location consistency: **0.876** (threshold 0.8)
* median patch NCC: 0.9601
* caught by the new criterion: **yes**
* caught by the legacy dHash criterion: **no** (dHash-256 distance 33, threshold 4)

## Limitations

* The criterion is quadratic in the number of candidate pairs.  It is a   **verification** stage: a cheap pre-filter proposes candidates and   this criterion decides them.  A pair the pre-filter never proposes   is never checked, so the pre-filter's recall is part of the   criterion's recall.
* The criterion is **reported**, never acted on automatically.  Removing   a record from an experiment is an explicit, separately audited   decision.
* It needs OpenCV.  Without it the module reports 'not evaluated'   rather than silently calling a pair distinct.
* A duplicate re-shot under a very different illumination *and* framing   could fall outside the patch grid's tolerance.
