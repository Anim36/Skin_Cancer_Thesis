# Recommended Implementation Plan — Pre-Defence Upgrade

**Status:** proposal only. No code has been changed. Awaiting explicit approval.
**Constraint:** the audited manifest, the existing checkpoints and all original
dataset files are treated as immutable. No training is started by any phase
below except where the phase explicitly says "training run" and that run is
gated on approval.

---

## Operating principles for every phase

1. **The audited manifest is read-only.** The file
   `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` is never
   written, re-sorted, re-split or regenerated. Its SHA-256 is re-verified at
   the start and end of every phase that touches data code.
2. **`--force` is never used** on the manifest or on the dataset preparation
   pipeline.
3. **Training data only for fitting.** The metadata encoder, the class weights
   and any scaler are fitted on the train split exclusively. Validation is used
   for model selection only. Test is never touched during development.
4. **Every new module ships with a test.** A phase is not complete until its
   tests exist and pass.
5. **Existing checkpoints are never overwritten.** New runs go to new
   directories under `runs/`.
6. **One phase at a time**, each ending with a reportable result.

---

## Phase 0 — Preservation and baseline verification

**Goal:** establish an unimpeachable baseline before touching anything, and
freeze the current state.

**Files to create**
- `reports/predefence_upgrade/baseline_verification.md` — the evidence record
- `scripts/verify_audit_integrity.py` — reusable manifest digest + integrity check

**Files to modify:** none.

**Reusable existing components:** `data/pipeline.py::_validate_audited_manifest`,
`tests/test_audited_manifest.py`, `tests/test_pre_training_safety.py`.

**Required tests**
- Manifest SHA-256 equals `7d49ab5f…c91a2`.
- Row count 21,219; splits 15,024 / 3,077 / 3,118; class counts unchanged.
- All five existing checkpoint sets load with `build_model_from_checkpoint_payload`.
- `prepare_data_from_audited_manifest` still returns `metadata_encoder is None`
  (the current, documented behaviour) — this pins the baseline.

**Expected deliverables:** a verified baseline record; the exact V3 metrics
already on disk, re-read from `runs/hybrid_20261109-181003/`, explicitly
labelled as *already-exposed* results.

**Dependencies:** none.

**Risks & fallback:** if the manifest digest does not match, **stop** — the
data has drifted and every downstream conclusion is invalid.

---

## Phase 1 — Dataset and metadata compatibility

**Goal:** make the existing clinical metadata actually reach the classifier,
without touching the audited split.

**Files to modify**
- `data/metadata.py` — add per-source field aliases (`age_approx`→`age`,
  `anatom_site_general`→`localization`, `gender`→`sex`)
- `data/loaders/isic2019.py` — declare `metadata_columns` and the alias map
- `data/pipeline.py` — join metadata onto the audited manifest rows **by
  `image_id`**, populate `has_metadata`/`metadata`, fit the encoder on train only
- `configs/dataset.yaml` — `metadata.source_datasets: ["ham10000", "isic2019"]`

**Files to create**
- `tests/test_metadata_join.py`

**Reusable existing components:** `MetadataEncoder.fit/transform`,
`MetadataEncoderNetwork`, `data/datasets.py::SkinCancerDataset` (already
supports an attached metadata vector), `tests/test_metadata.py` (16 tests).

**Required tests**
- The joined frame has **exactly** the same rows, order, `image_id` values and
  `split` values as the unjoined frame — assert equality, not just counts.
- The metadata encoder is fitted **only** on the train split (assert the fitted
  medians/vocabularies change when the train split changes, and do **not**
  change when only the test split changes).
- The target-leakage guard still rejects a target-like column.
- A row with all three fields missing is encoded as *missing*, not as an
  imputed real value.
- Metadata coverage per split is within the audited bounds (≥97 % all-three).

**Expected deliverables:** a metadata-enabled dataset path with `metadata_dim > 0`;
a metadata coverage report; a written justification of the per-source field
aliasing.

**Dependencies:** Phase 0.

**Risks & fallback**
- *Risk:* the join could alter the split. **Fallback:** the join is a pure
  left-join keyed on `image_id`; a test asserts row-for-row equality.
- *Risk:* ISIC2019's `anatom_site_general` vocabulary differs from HAM10000's
  `localization`. **Fallback:** keep them as two separate categorical fields
  (`localization_ham`, `localization_isic`) rather than forcing a false
  equivalence, and document the difference. Cross-dataset comparability of
  anatomical site is a genuine limitation.
- *Risk:* HAM10000 and ISIC2019 use different sex vocabularies (`female`/`male`
  in both, plus `unknown` in HAM10000). **Fallback:** normalise the casing and
  map `unknown` to the `<MISSING>` token.

---

## Phase 2 — Image enhancement pipeline

**Goal:** confirm the enhancement stage matches the target architecture and
quantify each step.

**Files to modify:** `configs/dataset.yaml` only (enable `denoise` behind an
explicit ablation flag), plus any documentation of the pipeline order.

**Files to create**
- `scripts/ablate_preprocessing.py` — runs the enhancement ablation on the
  **training/validation** split only

**Reusable existing components:** `data/preprocessing.py` in full,
`data/augmentation.py` in full, `tests/test_preprocessing.py` (20 tests).

**Required tests**
- Pipeline order is exactly: hair removal → resize → CLAHE → denoise →
  normalise. Assert via a call-order trace.
- Hair removal runs at original resolution (before resize) — assert that the
  hair map is computed on the full-resolution image.
- CLAHE leaves chroma untouched: assert the a/b channels of LAB are unchanged
  up to rounding.
- Augmentation is **never** applied in val/test: assert identical outputs for
  the same image with `train=False` across two calls.
- Originals are never modified: assert file hashes unchanged after a pipeline run.

**Expected deliverables:** an enhancement ablation table (hair removal, CLAHE,
denoising, normalisation) on validation.

**Dependencies:** Phase 0 (independent of Phase 1).

**Risks & fallback:** denoising is a per-image operation costing CPU time
(`fastNlMeansDenoisingColored` is expensive). With 8 cores this may become the
data-loader bottleneck. **Fallback:** measure the per-image cost first; if it
dominates, precompute the enhanced images to a cache directory — but only as a
derived cache, never overwriting the originals.

---

## Phase 3 — U-Net segmentation

**Goal:** train the lesion segmenter and integrate its output into the
classification pipeline.

**Files to modify**
- `models/hybrid_model.py` — reconsider the `0.2` background fill in
  `apply_segmentation` (normalised space) and document the choice
- `configs/model.yaml` — `hybrid.unet_checkpoint` path, `hybrid.use_segmentation`

**Files to create**
- `reports/predefence_upgrade/segmentation_validation.md` — Dice/IoU on
  ISIC2018 Task 1

**Reusable existing components:** `models/unet.py` in full,
`data/segmentation_dataset.py` in full, `training/train_unet.py` in full,
`tests/test_segmentation_and_splitting.py` (22 tests), `explainability/segmentation_viz.py`.

**Required tests**
- `use_segmentation=True` without a checkpoint raises `RuntimeError` (the
  existing safety gate must survive every change).
- `use_segmentation=True` with a checkpoint loads it with `strict=True`.
- The segmenter is frozen: no parameter has `requires_grad=True`, and a
  classification backward pass produces **no** gradient on the U-Net.
- `apply_segmentation` returns the same shape and dtype as its input.
- The mask is binary (values in {0, 1}).

**Expected deliverables:** a trained U-Net checkpoint under
`checkpoints/unet/`, a Dice/IoU validation report on ISIC2018 Task 1, and
overlay figures.

**Dependencies:** Phase 0.

**Risks & fallback**
- *Risk:* the U-Net is trained on ISIC2018 Task 1 and applied to HAM10000 and
  ISIC2019, whose images have different capture characteristics.
  **Fallback:** report the cross-dataset transfer explicitly; compare the
  effect of segmentation on classification per dataset. If the effect is
  negative on one dataset, report that — do not cherry-pick.
- *Risk:* the `0.2` background fill is meaningless in normalised space.
  **Fallback:** alternatives are (a) a per-image mean fill, (b) lesion
  cropping to the mask bounding box, (c) keep the current fill and document
  it. Decide with an ablation.
- *Risk:* the ISIC2018 Task 1 split is separate from the audited split, so the
  segmentor sees images that are *not* in the classifier's training set. This
  is acceptable (it is an external supervised model) but must be stated.

**Explicit limitation to carry into the thesis:** no ground-truth mask exists
for any of the 21,219 audited images. Segmentation accuracy is validated on
ISIC2018 Task 1 only.

---

## Phase 4 — EfficientNetV2 feature extraction

**Goal:** verify the backbone is fit for the target architecture; no change
expected.

**Files to modify:** none.

**Files to create**
- `reports/predefence_upgrade/backbone_verification.md`

**Reusable existing components:** `models/efficientnetv2.py` in full,
`tests/test_pretrained_weights.py` (14 tests).

**Required tests**
- `feature_dim == 1280`; output shape `(N, 1280)`.
- `PretrainedWeightsError` is raised (not swallowed) when the weights cannot be
  loaded.
- The 4-D map from `model.forward_features` is `(N, 1280, 7, 7)` at 224×224.
- The pretrained-weight fingerprint check still distinguishes pretrained from
  random initialisation.

**Expected deliverables:** a verification note confirming the backbone is
technically suitable and unchanged.

**Dependencies:** Phase 0.

**Risks & fallback:** none material. `tf_efficientnetv2_s` is the only timm
name in the family with ImageNet weights; the config already pins it.

---

## Phase 5 — Clinical metadata encoder

**Goal:** confirm the encoder is correctly wired once Phase 1 delivers data.

**Files to modify:** none expected (the network is complete).

**Files to create**
- `reports/predefence_upgrade/metadata_encoder_validation.md`

**Reusable existing components:** `models/metadata_encoder.py` in full,
`data/metadata.py`, `tests/test_metadata.py`.

**Required tests**
- Output shape `(N, 64)`; the missing-metadata embedding is added **only** for
  samples flagged missing.
- BatchNorm1d is disabled for a batch of one in training mode.
- The encoder is fitted on train only (re-assert the Phase 1 guarantee at the
  model level).
- The metadata branch degrades gracefully: a sample with no metadata still
  produces valid logits.

**Expected deliverables:** a validation note; the `metadata_dim` used in the
configuration (recorded in the run's `data_summary.json`).

**Dependencies:** Phase 1.

**Risks & fallback:** a 64-dim metadata embedding could dominate a 1280-dim
image embedding in the concat. **Fallback:** the existing `fusion.gated` and
`fusion.attention` strategies exist precisely for this; run them as ablations.

---

## Phase 6 — Feature fusion

**Goal:** confirm the fusion layer combines image and metadata correctly and
supports missing metadata.

**Files to modify:** `models/fusion.py` — add a documented post-fusion
attention hook (the slot the Phase 7 module plugs into); remove or wire up the
dead `fusion.missing_metadata_fallback` key.

**Files to create:** none required beyond tests.

**Reusable existing components:** `FusionLayer` with all four strategies,
`tests/test_models.py`.

**Required tests**
- Concat fusion: `(N, 1280) ⊕ (N, 64) → (N, 256)`.
- `metadata_features=None` falls back to the image-only projection without
  raising.
- All four strategies produce the same output shape.
- Batch-size mismatch between the two branches raises `ValueError`.
- Gradient flows from the fused output back into **both** branches.

**Expected deliverables:** a verified fusion layer with a post-fusion
attention slot.

**Dependencies:** Phase 1, Phase 5.

**Risks & fallback:** none material.

---

## Phase 7 — Attention integration

**Goal:** place the attention module after fusion as the target architecture
requires, without breaking the existing pre-fusion path.

**Files to modify**
- `models/attention.py` — add a 1-D-capable channel attention and (optionally)
  a projected-grid CBAM; keep `ChannelAttention`/`SpatialAttention`/`CBAM`
  unchanged for the pre-fusion path
- `models/hybrid_model.py` — implement `attention.apply_on: pre_fusion |
  post_fusion`; the current code raises `ValueError` for anything but
  `"features"` and must be extended, not loosened
- `configs/model.yaml` — the new `apply_on` values; `attention.enabled`

**Files to create**
- `tests/test_attention_positions.py`

**Reusable existing components:** `models/attention.py` (all three modules),
`build_attention`, `HybridSkinCancerModel.extract_image_features`.

**Required tests**
- Pre-fusion path is **unchanged**: output logits are numerically identical to
  the pre-change model for the same seed and input (a golden-value regression
  test).
- Post-fusion path: fused `(N, 256)` → attention → `(N, 256)`; the tensor
  dimension is preserved exactly.
- Gradient flows through the attention into the fusion output and onward into
  both the image and metadata branches.
- Post-fusion attention is **channel-only** (or projected-grid) — assert that
  the spatial weight map is not a degenerate single-position map, or that the
  mode is explicitly channel-only.
- `attention.apply_on: pooled` / `both` — either implement them or assert they
  raise a clear, documented error.

**Expected deliverables:** both attention positions available and ablatable;
a documented decision record on which one the thesis reports.

**Dependencies:** Phase 6.

**Risks & fallback**
- *Risk:* changing `HybridSkinCancerModel` invalidates the existing
  checkpoints. **Fallback:** keep the default `apply_on: pre_fusion` so the
  stored `model_config` still reconstructs; add an architecture version tag
  (Phase 0) and refuse to load a mismatched checkpoint with a clear message.
- *Risk:* the projected-grid variant adds parameters that could overfit.
  **Fallback:** the channel-only variant is the minimal-risk option; run both
  as ablations and report the difference.

---

## Phase 8 — Dense classification and Softmax

**Goal:** confirm the head and the softmax output.

**Files to modify:** none expected.

**Files to create**
- `reports/predefence_upgrade/class_output_validation.md`

**Reusable existing components:** `models/classifier.py`,
`models/losses.py`, `HybridSkinCancerModel.predict_proba`.

**Required tests**
- Logits shape `(N, 7)`; the class order is exactly
  `MEL, NV, BCC, AKIEC, BKL, DF, VASC`.
- Softmax output sums to 1.0 within 1e-6 and every value is in [0, 1].
- The weighted focal loss reduces exactly to weighted cross-entropy at
  `gamma=0`.
- Class weights are computed from the train split only.
- BatchNorm is disabled for a batch of one.

**Expected deliverables:** a validation note; the canonical class order
confirmed against the manifest.

**Dependencies:** Phase 7.

**Risks & fallback:** none material.

---

## Phase 9 — Grad-CAM explainability

**Goal:** produce class-specific heatmaps and a correct/incorrect example
report.

**Files to modify**
- `models/hybrid_model.py` — `gradcam_target_layer()` must return a 4-D conv
  module when attention is post-fusion
- `configs/model.yaml` — `gradcam.target_layer_names`

**Files to create**
- `scripts/report_gradcam_examples.py` — selects correct and incorrect
  predictions per class and writes the figures
- `reports/predefence_upgrade/gradcam_validation.md`

**Reusable existing components:** `explainability/gradcam.py` in full,
`explainability/visualization.py`, `explainability/segmentation_viz.py`,
`tests/test_end_to_end.py::test_gradcam_explanation_is_produced`.

**Required tests**
- Heatmap shape `(N, 224, 224)`, values in [0, 1]; overlay shape `(N, 224, 224, 3)`.
- The heatmap is class-specific: explaining class A differs from explaining
  class B for the same image.
- Gradients are captured even when the caller is inside `torch.no_grad()` (the
  existing bug class this code already guards against).
- With post-fusion attention, `gradcam_target_layer()` returns a 4-D module
  and the heatmap is not uniform.
- The reporter produces at least one correct and one incorrect example for a
  class where they exist.

**Expected deliverables:** a Grad-CAM figure set with correct and incorrect
examples per class, ready for the thesis.

**Dependencies:** Phase 7 (and Phase 3 if segmentation overlays are wanted).

**Risks & fallback**
- *Risk:* Grad-CAM on a fused 1-D representation is meaningless.
  **Fallback:** keep the target layer on the backbone's last conv — the
  backbone map is always 4-D, regardless of where attention sits.
- *Risk:* a class may have no incorrect prediction. **Fallback:** report the
  actual counts rather than forcing an example.

---

## Phase 10 — Testing and validation experiments

**Goal:** run the controlled experiments that the thesis needs, on the
train/validation split, without touching the test set.

**Files to modify**
- `training/ablation_study.py` — extend with the new ablation axes
- `configs/training.yaml` — experiment matrix

**Files to create**
- `reports/predefence_upgrade/validation_experiment_results.md`

**Reusable existing components:** `training/ablation_study.py`,
`training/hyperparameter_search.py`, `training/trainer.py`,
`tests/test_training_evaluation.py` (24 tests),
`tests/test_resume_reproducibility.py`.

**Required tests**
- The ablation runner does not touch the test split (assert the test loader is
  never iterated).
- Every run writes its config, seed and manifest digest into its summary.
- A run can be resumed and reproduces the same trajectory
  (`test_resume_reproducibility.py`).

**Ablation matrix (all on train/validation):**

| Axis | Values |
|---|---|
| Attention position | pre-fusion CBAM, post-fusion channel, post-fusion projected-grid, none |
| Metadata branch | off, on (HAM10000+ISIC2019) |
| Segmentation | off, on (U-Net) |
| Enhancement | with/without CLAHE, with/without denoise |
| Loss | weighted focal, weighted CE (already implemented) |
| Fusion | concat, gated, attention, concat_gated |

**Expected deliverables:** the ablation tables that become the thesis's
Chapter 4/5 evidence.

**Dependencies:** Phases 1–9.

**Risks & fallback**
- *Risk:* each run on a GTX 1070 is slow. **Fallback:** prioritise the axes
  that map onto the ten target components; run the loss comparison last since
  it already exists (V1 vs V2).
- *Risk:* **over-fitting the validation split through repeated ablation.**
  Mitigation: declare the number of runs up front, treat validation as a
  development instrument, and reserve the final claim for a documented
  holdout protocol (Phase 11).

---

## Phase 11 — Final evaluation and thesis reporting

**Goal:** produce the final numbers with the correct epistemic framing.

**Files to modify**
- `evaluation/evaluate.py` — support the final reporting mode

**Files to create**
- `reports/predefence_upgrade/final_evaluation.md`
- `reports/predefence_upgrade/thesis_claims_matrix.md` — every claim mapped
  to the evidence that supports it

**Reusable existing components:** `evaluation/evaluate.py` in full,
`explainability/visualization.py`.

**Required tests**
- The final evaluation script records the manifest digest, the checkpoint
  digest and the config with every reported metric.
- No metric is emitted without a corresponding measurement.

**Expected deliverables**
- A final metrics table on the evaluation protocol agreed in Phase 10.
- A claims matrix stating, for each thesis claim, the experiment that
  supports it and its limitations.

**Mandatory framing constraints**
1. The V1/V2/V3 test sets have already been exposed. Their numbers are
   reported as *exposed development results*, never as independent unbiased
   final test results.
2. If the final numbers still come from the existing test split, this must be
   stated explicitly in the thesis. The defensible alternative is a fresh,
   documented holdout carved from the training split with a new digest,
   leaving the exposed test set untouched for reporting only.
3. No accuracy figure is stated without a measured run behind it. No "90 %" or
   "95 %" claim appears without one.
4. Segmentation performance is reported on ISIC2018 Task 1, with the explicit
   statement that no ground-truth masks exist for the audited images.
5. ISIC2019 AK and SCC are reported as excluded, never as remapped.

**Dependencies:** Phase 10.

**Risks & fallback:** the exposed-test-set problem is the biggest scientific
risk in the project and **cannot be fixed by more training**. The fallback is
honest framing plus a new holdout.

---

## Safest implementation order

The phases are listed in the order they should be executed. The rationale:

1. **Phase 0 first, always.** It pins the manifest digest and the baseline.
   Every later phase re-verifies it, so a drift is caught immediately.
2. **Phase 1 before 5 and 6.** The metadata encoder and the fusion layer are
   inert without data. Doing the data plumbing first means the model phases
   have something real to integrate.
3. **Phase 2 and 3 are independent of 1** and can run in parallel with each
   other, but both come after 0.
4. **Phase 4 needs no work** — it is a verification phase.
5. **Phases 5 → 6 → 7 → 8 are strictly sequential** because each consumes the
   previous one's output shape.
6. **Phase 9 after 7**, because the Grad-CAM target layer depends on where
   attention sits.
7. **Phase 10 last**, because it must test the final architecture.
8. **Phase 11 last**, because it reports the experiments.

**Critical path:** 0 → 1 → 5 → 6 → 7 → 8 → 9 → 10 → 11.
**Parallel track:** 0 → 2, 0 → 3, 0 → 4.

**Gates**
- Do not start Phase 1 without approval of the metadata-join design (it is the
  only phase that reads data not currently in the manifest).
- Do not start Phase 3's training run without approval.
- Do not start any Phase 10 run without approval, and define the run count
  up front.

---

## Hardware feasibility (GTX 1070, 8 GiB)

Measured on the actual card with one forward + backward pass per configuration:

| Configuration | Batch | Peak CUDA allocated |
|---|---|---|
| Image only, AMP on, backbone trainable | 16 | 0.78 GiB |
| Image only, AMP on, backbone trainable | 8 | 0.46 GiB |
| Image + metadata (dim 7), AMP on | 16 | 0.78 GiB |
| Image + metadata + frozen U-Net, AMP on | 16 | **1.02 GiB** |
| Image + metadata + frozen U-Net, AMP on | 8 | 0.58 GiB |
| Image + metadata, **AMP off** | 16 | 1.39 GiB |
| Image + metadata, **AMP off** | 8 | 0.87 GiB |
| Image + metadata, AMP on, **backbone frozen** | 16 | 0.78 GiB |

**Verdict: the 8 GiB card is not the binding constraint.** Even the heaviest
configuration (metadata + U-Net + AMP) peaks at 1.02 GiB — 12 % of the card.
The historical batch size of 8 was conservative; **batch 16 fits comfortably**,
and batch 32 would likely fit too.

**The binding constraint is CPU/RAM, not VRAM:**
- 15.88 GiB RAM total, 8 logical cores, and only ~5.9 GiB free at audit time.
- DullRazor hair removal and CLAHE run per image on the CPU and are the real
  throughput limit.
- `fastNlMeansDenoisingColored` (if denoising is enabled) is substantially more
  expensive than the other steps and will likely become the bottleneck.

**Recommendations**

| Setting | Recommendation | Basis |
|---|---|---|
| Batch size | **16** (the config default) | 0.78–1.02 GiB peak; fits with large headroom |
| AMP | **Keep enabled** | halves the memory; `float16` is well supported on Pascal |
| `channels_last` | leave **false** for AMP fp16 on Pascal; no measured benefit | — |
| `num_workers` | **4** (config default) — tune to 2 if RAM pressure appears | 8 cores; 4 workers with prefetch 2 ≈ 220 MiB of buffers |
| Freezing strategy | **Staged**: freeze the backbone for the first N epochs, then unfreeze the last 2 blocks | matches the existing `unfreeze_last_n_blocks: 2`; lowers early-epoch VRAM and stabilises the head |
| Segmenter | **Frozen** (`freeze_segmentation: True`) | the U-Net is trained separately; keeping it frozen avoids storing its gradients |
| `cudnn.benchmark` | keep `true` | the input size is fixed at 224×224 |

**Risk:** with 16 GB of shared RAM and 28 GiB of raw data on disk, the data
loader is I/O bound on the DullRazor/CLAHE CPU cost, not on the GPU. The GPU
will idle. Mitigation: keep the preprocessing cache idea in reserve (Phase 2
fallback), and do not increase `num_workers` beyond 4 on this machine.
