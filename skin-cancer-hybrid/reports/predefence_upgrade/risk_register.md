# Risk Register — Pre-Defence Upgrade

**Scope:** risks identified during the read-only audit, with severity,
likelihood, mitigation and fallback.
**Assessment date:** audit completion.
**Nothing in this register has been mitigated yet — no code was changed.**

---

## Severity scale

| Level | Meaning |
|---|---|
| **Critical** | Would invalidate a thesis claim or the dataset's integrity |
| **High** | Would block a target component or produce a misleading result |
| **Medium** | Would degrade quality or cost significant time |
| **Low** | Cosmetic, minor, or easily absorbed |

---

## R-01 — Exposed test sets (CRITICAL, already realised)

**Description.** The V1, V2 and V3 test splits have already been inspected
and used. `runs/` contains V1 (`hybrid_full_20261108`), V2
(`hybrid_v2_weighted_ce_20261108`) and V3 (`hybrid_20261109-181003`), plus
baseline and smoke runs, and `reports/` holds
`final_hybrid_test_20261108/`, `v1_validation_20261109/` and
`v2_weighted_ce_validation_20261109/`. Any test-split metric is therefore
contaminated by repeated exposure.

**Impact.** A final "test accuracy" from this split is not an unbiased
estimate of generalisation. Presenting it as such is the most likely way to
invalidate the thesis.

**Mitigation.** (a) Label every existing test-split number as *exposed
development results* in the thesis, explicitly. (b) Define a **new
holdout** carved from the training split under a documented, freshly digested
protocol, and reserve the exposed test split for final reporting only — never
for selection. (c) Fix the number of evaluation runs up front.

**Fallback.** If a new holdout is not adopted, the thesis must state plainly
that the reported figures come from an exposed split and present the
validation-based ablation results as the primary evidence.

**Owner.** Phase 10–11.

---

## R-02 — Segmentation ground truth absent for the audited data (CRITICAL, data-blocked)

**Description.** The audited manifest contains 21,219 images from HAM10000 and
ISIC2019. **Zero** ground-truth lesion masks exist for any of them. The only
masks on disk are 2,594 ISIC2018 Task 1 masks, and ISIC2018 contributes
**zero** rows to the audited manifest (exactly 1 mask image id appears in the
manifest, as an id collision with a HAM10000 row).

**Impact.** Validated segmentation performance on the classification data is
impossible. A claim such as "the U-Net achieved X % Dice on the training
data" would be false.

**Mitigation.** Train the U-Net on ISIC2018 Task 1 and report its Dice/IoU
**there**. Apply it to the audited data as a general-purpose segmenter and
report the classification effect as an ablation, per dataset.

**Fallback.** If the cross-dataset transfer proves unreliable, keep the
segmentation stage as a documented, ablated component that is *off* in the
primary model — with the negative result reported. A negative finding is a
legitimate thesis result; a fabricated metric is not.

**Owner.** Phase 3, Phase 11.

---

## R-03 — Metadata is blocked by plumbing, not by data (HIGH, mitigable)

**Description.** Age, sex and localization exist for ≥98.3 % of audited rows
(HAM10000 99.4 %, ISIC2019 98.3 %), with coverage uniform across splits
(97.7–99.7 %). Yet the metadata branch never activates because:
`data/pipeline.py::prepare_data_from_audited_manifest` hardcodes
`adapted["has_metadata"] = False` and `adapted["metadata"] = "{}"`, and
`configs/dataset.yaml` restricts `metadata.source_datasets` to
`["pad_ufes20"]`, which is not in the manifest. `data/loaders/isic2019.py`
declares `metadata_columns = ()`.

**Impact.** The whole clinical-metadata component of the target architecture
is inert. A reviewer checking the config against the thesis architecture would
find the metadata encoder disabled.

**Mitigation.** Phase 1: join the metadata onto the manifest rows by
`image_id`, fit the encoder on the train split only, and re-test.

**Fallback.** If the join proves fragile, ship the metadata branch as a
separate, clearly-scoped experiment (metadata available for one dataset at a
time) rather than a partial, inconsistent join.

**Owner.** Phase 1.

---

## R-04 — Post-fusion spatial attention is not implementable as specified (HIGH, design decision)

**Description.** The target architecture requires `Fusion → Attention →
Dense Classifier` with **spatial** and channel attention. The fused vector is
1-D `(N, 256)`. Verified: `CBAM`, `ChannelAttention` and `SpatialAttention` all
raise `RuntimeError` on a 1-D input, because they assume a channel dimension
with a spatial axis. The `(N, D, 1, 1)` workaround makes the spatial map
collapse to a single position — a learned scalar, not a spatial attention.

**Impact.** The architecture as described cannot be implemented literally with
the existing modules. Either the thesis architecture is described more
precisely, or a new module is introduced.

**Mitigation.** Implement the post-fusion attention as an explicit, documented
choice among: (A) keep attention pre-fusion, (B) channel-only post-fusion,
(C) post-fusion on a learned projected grid. Make the position a config field
so all three are ablatable, and report the comparison.

**Fallback.** Option (A) — attention before fusion on the 4-D backbone map — is
the theoretically standard placement (CBAM is designed for convolutional
feature maps) and requires no new module. The thesis then documents the
deviation from the Pre-Defence sketch and justifies it on technical grounds.

**Owner.** Phase 7.

---

## R-05 — Cross-dataset anatomical-site incomparability (HIGH)

**Description.** HAM10000's `localization` (15 values: abdomen, back, lower
extremity, …) and ISIC2019's `anatom_site_general` are different vocabularies
recording the same anatomical concept at different granularity and naming
conventions. Merging them into one categorical field asserts an equivalence
that the data does not strictly support.

**Impact.** A single shared "lesion location" feature could mislead the model
and is hard to defend in review.

**Mitigation.** Keep them as two separate categorical fields
(`localization_ham`, `localization_isic`) and document the limitation, or
define an explicitly documented harmonisation map and report it. The
preference is to keep them separate unless a validated mapping exists.

**Fallback.** Drop the location feature and keep only age and sex, which are
directly comparable (both `male`/`female` vocabularies).

**Owner.** Phase 1.

---

## R-06 — Segmentation blending uses an arbitrary constant in normalised space (MEDIUM)

**Description.** `HybridSkinCancerModel.apply_segmentation` fills the
background with the constant `0.2`. The image has already been ImageNet-
normalised, so `0.2` is not "black" — it is an arbitrary point in normalised
space, and the value is applied identically to all three channels.

**Impact.** The masked-out background carries a colour cast that the backbone
never saw during pretraining, potentially degrading rather than helping.

**Mitigation.** Evaluate three alternatives on the validation split: (a) the
current constant fill, (b) a per-image mean fill, (c) cropping to the lesion
bounding box. Pick by validation macro-F1.

**Fallback.** Keep the current behaviour and document it. It is not
scientifically wrong, only unprincipled.

**Owner.** Phase 3.

---

## R-07 — Architecture change invalidates existing checkpoints (MEDIUM)

**Description.** Five checkpoint sets exist under `runs/`. Once
`HybridSkinCancerModel` changes, `build_model_from_checkpoint_payload` will
fail its `strict=True` load. Failing loudly is correct, but an unclear error
message ("missing keys") would be misread as corruption.

**Impact.** Historical results could not be reproduced with the new code, and
the baseline comparison would be lost.

**Mitigation.** (a) Keep `attention.apply_on` defaulting to the current
behaviour so the stored `model_config` still reconstructs. (b) Add an
architecture version tag and a clear error message on mismatch. (c) Record the
pre-change baseline metrics before touching the model (Phase 0).

**Fallback.** Evaluate the historical checkpoints through a frozen, tagged
copy of the pre-change model class, kept purely for reproducibility.

**Owner.** Phase 0, Phase 7.

---

## R-08 — Validation over-fitting through repeated ablation (MEDIUM)

**Description.** Phase 10 proposes a 6-axis ablation matrix (attention
position, metadata, segmentation, enhancement, loss, fusion). Each run
selects on `val_macro_f1`. Running many configurations and reporting the best
one converts the validation split into a second training set.

**Impact.** The reported validation numbers become optimistically biased in the
same way the test set already is — reproducing R-01 on a different split.

**Mitigation.** Declare the run count in advance. Treat the ablation as
*explanatory* (what does each component contribute) rather than *selective*
(what is the best configuration). Report the full matrix, not the best cell.
Where a final configuration must be chosen, choose it on the validation split
once and report the final numbers on the reserved protocol.

**Fallback.** If the matrix is too large, reduce to the axes that map directly
onto the ten target components and drop the loss and fusion axes, which are
already covered by existing V1/V2 runs.

**Owner.** Phase 10.

---

## R-09 — Class imbalance (51.4 % NV) masks minority-class failure (MEDIUM)

**Description.** NV is 51.4 % of the data; VASC is 1.2 % (253 rows: 195
train / 30 val / 28 test). DF 239 rows; AKIEC 327 rows.

**Impact.** A model can reach a high accuracy while completely failing on the
clinically important classes — precisely the failure mode the weighted focal
loss exists to prevent. Accuracy alone would be misleading.

**Mitigation.** Macro-F1 as the primary metric (already the case). Report
per-class recall for all seven classes. Report the confusion matrix. Keep the
class-weight cap at ratio 10 so a rare class cannot dominate the loss.

**Fallback.** If minority-class recall remains poor, report it honestly as a
finding and discuss it as the central limitation — this is a legitimate and
often expected thesis outcome for real dermoscopy data.

**Owner.** Phase 10, Phase 11.

---

## R-10 — Taxonomy exclusion weakens AKIEC (MEDIUM)

**Description.** The 7-class head excludes ISIC2019's 867 AK and 628 SCC
images, leaving AKIEC with 327 rows — all from HAM10000. Meanwhile 14,124
ISIC2019 images on disk are not in the audited manifest at all.

**Impact.** AKIEC is trained on 230 images from a single source dataset. It is
the class most exposed to source-specific appearance bias.

**Mitigation.** Report the per-class source composition. Do **not** map AK to
AKIEC — the AK/SCC boundary is histopathological and dermoscopy cannot
resolve it; the project's rule 3 forbids it without validated justification.
If the thesis needs a stronger AKIEC class, the honest route is to add the
harmonisation rule as a **separately validated, separately reported** label
space, not to silently enlarge the existing one.

**Fallback.** Keep the current 7-class head and report AKIEC's limited source
diversity as a limitation.

**Owner.** Phase 11.

---

## R-11 — CPU/RAM bottleneck, not VRAM (MEDIUM)

**Description.** Measured peak CUDA memory is only 0.78–1.02 GiB for the
heaviest configuration on an 8 GiB card. The real limit is CPU: 8 cores,
15.88 GiB RAM with only ~5.9 GiB free at audit time, 28.14 GiB of raw data,
and per-image DullRazor + CLAHE work on every sample. Enabling denoising
(`fastNlMeansDenoisingColored`) would make this substantially worse.

**Impact.** The GPU idles while the data loader works. Runs take longer than
the VRAM budget would suggest.

**Mitigation.** `num_workers: 4`; batch 16; AMP on. Measure the per-image
preprocessing cost before enabling denoising.

**Fallback.** A derived cache of enhanced images in a separate directory —
never overwriting the originals. The cache must be regenerable from the
originals and documented as derived data.

**Owner.** Phase 2, Phase 10.

---

## R-12 — Dead and unimplemented configuration keys (LOW)

**Description.** `configs/model.yaml` declares `fusion.missing_metadata_fallback:
"learned_token"`, which no code reads (the real fallback is
`MetadataEncoderNetwork.missing_embedding`). `attention.apply_on` documents
`"pooled" | "both"`, which `extract_image_features` rejects with a
`ValueError`.

**Impact.** A reviewer comparing the config to the code finds documented
behaviour that does not exist.

**Mitigation.** Wire up or remove each key. Add a test that every config key
under `model:` is either read by the code or explicitly marked as reserved.

**Fallback.** Remove the keys.

**Owner.** Phase 6, Phase 7.

---

## R-13 — `phash_group` is a placeholder, not a grouping column (LOW, documentation risk)

**Description.** `phash_group` is populated for all 21,219 rows, but every value
is unique (`IMAGE:ISIC_0024306` form). It carries no grouping information.
The real grouping is `split_group_id` (10,686 groups, 0 spanning splits,
verified against the raw HAM10000 and ISIC2019 `lesion_id` columns).

**Impact.** A thesis table presenting `phash_group` as a perceptual-hash
cluster would be inaccurate.

**Mitigation.** Describe `split_group_id` as the grouping column and
`phash_group` as a per-image placeholder in the data description.

**Fallback.** n/a — documentation only.

**Owner.** Phase 0, Phase 11.

---

## R-14 — Identifier semantics: lesion ID is not a patient ID (LOW, integrity)

**Description.** `patient_id` is empty in all 21,219 manifest rows. HAM10000's
`lesion_id` groups 10,015 images into 7,470 lesions (1,956 with more than one
image) — it is a **lesion** identifier. ISIC2019's `lesion_id` groups 11,207
manifest rows into 3,218 lesions. A dataset without patient identifiers cannot
support patient-level leakage analysis.

**Impact.** Calling `lesion_id` a patient ID would be a factual error.
Claiming patient-level independence would be unsupportable.

**Mitigation.** Describe the grouping as lesion-level throughout. State that
no patient identifier exists and that lesion-level grouping is the strongest
available guarantee.

**Fallback.** n/a — reporting discipline.

**Owner.** Phase 0, Phase 11.

---

## R-15 — ISIC2019 id-collision misreading (LOW, integrity)

**Description.** 130 of the 867 ISIC2019 AK image ids appear in the audited
manifest — but as **HAM10000** rows labelled AKIEC, because HAM10000 and
ISIC2019 share the `ISIC_*` id namespace. They are not relabelled ISIC2019 AK
samples.

**Impact.** A careless check ("are any ISIC2019 AKIEC images in the manifest?
130 ids match → yes") would reach the wrong conclusion and could trigger an
incorrect "the mapping is wrong" alarm, or worse, an incorrect remediation.

**Mitigation.** The check must be on `(dataset, native_label)` pairs, never on
`image_id` alone. Verified: **0** manifest rows have `native_label == "AK"`
and **0** have `dataset == "ISIC2019"` with `canonical_label == "AKIEC"`.

**Fallback.** n/a — the fact is already verified and recorded here.

**Owner.** Phase 0, Phase 11.

---

## Risk summary

| ID | Risk | Severity | Blocked by data? | Phase |
|---|---|---|---|---|
| R-01 | Exposed test sets | Critical | No | 10–11 |
| R-02 | No segmentation GT for audited rows | Critical | **Yes** | 3, 11 |
| R-03 | Metadata blocked by plumbing | High | No | 1 |
| R-04 | Post-fusion spatial attention infeasible as stated | High | No | 7 |
| R-05 | Cross-dataset site incomparability | High | No | 1 |
| R-06 | Arbitrary segmentation background fill | Medium | No | 3 |
| R-07 | Checkpoints invalidated by the change | Medium | No | 0, 7 |
| R-08 | Validation over-fitting | Medium | No | 10 |
| R-09 | Class imbalance | Medium | No | 10–11 |
| R-10 | AKIEC source diversity | Medium | No | 11 |
| R-11 | CPU/RAM bottleneck | Medium | No | 2, 10 |
| R-12 | Dead config keys | Low | No | 6–7 |
| R-13 | `phash_group` misdocumentation | Low | No | 0, 11 |
| R-14 | Lesion vs patient ID | Low | No | 0, 11 |
| R-15 | ISIC2019 id-collision misreading | Low | No | 0, 11 |

**Only one risk is genuinely blocked by data availability: R-02.** Everything
else is a design, plumbing or reporting problem that the plan in
`recommended_implementation_plan.md` addresses.
