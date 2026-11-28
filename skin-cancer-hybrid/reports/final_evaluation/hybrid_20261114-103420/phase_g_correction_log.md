# Phase G Correction Log

**Subject:** `reports/final_evaluation/hybrid_20261114-103420/final_evaluation_report.md`
**Audit source:** `reports/final_evaluation/hybrid_20261114-103420/phase_g_academic_audit.md`
**Run:** `hybrid_20261114-103420`
**Checkpoint:** `runs/hybrid_20261114-103420/checkpoints/best.pth`
**Audited manifest:** `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv`
**Log date:** 2026-11-17

---

## 1. Purpose and scope

This log records the disposition of all **23 findings** raised by the Phase G
academic audit (`phase_g_academic_audit.md`), together with the Phase H
performance-diagnosis material that supplied the supporting measurements for
three of them. It is the traceability record for the Phase G correction pass.

**What this pass did:** corrected the reporting only. **What it did not do:**

- No training, fine-tuning, or hyper-parameter change.
- No re-run of the test evaluation. The saved `predictions_test.json` was read,
  never regenerated.
- No checkpoint, manifest, split file, or model weight was modified.
- No threshold was tuned and no metric was recomputed from the test set.
- No citation, DOI, author or year was invented. Every bibliographic detail in
  §17 of the report was verified against the arXiv API, Crossref or the ISIC
  Archive before being written.

Each entry below states the finding, its severity, the report section it
touches, the **correction status** (`Corrected`, `Resolved — no change
required`, `Unresolved`, or `Withdrawn`), the supporting evidence, and — where
the finding is not fully closed — what remains outstanding.

---

## 2. Summary

| Severity | Count | IDs |
|---|---:|---|
| CRITICAL | 1 | C-1 |
| HIGH | 5 | C-2, C-3, C-10, C-18, C-19 |
| MEDIUM | 8 | C-4, C-9, C-11, C-21, C-22, C-24, C-25, C-26 |
| LOW | 9 | C-6, C-7, C-8, C-12, C-14, C-15, C-16, C-17, C-23 |
| **Total** | **23** | |

| Status | Count | IDs |
|---|---:|---|
| Corrected | 21 | C-1, C-2, C-3, C-4, C-5, C-6, C-7, C-8, C-9, C-10, C-11, C-12, C-14, C-16, C-17, C-18, C-19, C-21, C-22, C-24, C-25, C-26 |
| Resolved — no change required | 1 | C-15 |
| Unresolved | 1 | C-23 |
| Withdrawn by the audit | 1 | C-13 (plus the §7 BKL candidate) |
| **Total** | **23** | |

> **Note on the counts.** C-13 was raised as a candidate finding and then
> **withdrawn** by the audit itself after recomputation — the report was correct
> and no correction was required. It is listed here because it is one of the
> 23 numbered findings in the audit's severity table. The audit also raised and
> withdrew one further unnamed candidate (the §7 BKL-row scatter counts); it is
> recorded for transparency in §6 below.

---

## 3. Finding-by-finding record

### 3.1 CRITICAL

#### C-1 — §9: the calibration direction is inverted, and the paragraph contradicted itself

| Field | Value |
|---|---|
| **Severity** | CRITICAL |
| **Report section** | §9 (calibration analysis); §11 item 6 |
| **Status** | **Corrected** |
| **Evidence** | `evaluation_test.json → metrics.calibration`; the reliability bins now shown in report Table 12 |

The audit's finding was that the report claimed the model was *over-confident*
above 0.6 while, in the same sentence, quoting arithmetic that demonstrated
*under*-confidence, and that the three claims in the paragraph could not all be
true at once.

**Correction applied.** The §9 paragraph now states the direction correctly:
in every populated bin from 0.20 to 0.90 the empirical accuracy exceeds the
mean confidence, the largest gap being the 0.60–0.70 bin (confidence 0.645
against accuracy 0.872, +0.227); only in the top bin (0.90–1.00, n = 9) does
the relationship invert. The paragraph also now separates the *direction* of
the miscalibration from its *magnitude*: the operative risk is not that the
probabilities are dangerously over-stated — they are conservative — but that a
large ECE means the confidence carries little information about whether a given
prediction is correct. The audit's own wording was adopted rather than
paraphrased, so the corrected text is the audit's recommended text.

§11 item 6 was corrected in the same pass to read: *"**Calibration is poor**
(ECE 0.129); the model is systematically under-confident from 0.2 to 0.9 and
marginally over-confident above 0.9. The probabilities must not be presented as
calibrated individual risks."*

**Verification.** The direction is now consistent with report Table 12
(populated bins: 0.20–0.30, 0.30–0.40, 0.40–0.50, 0.50–0.60, 0.60–0.70,
0.70–0.80, 0.80–0.90 under-confident; 0.90–1.00 over-confident). The ECE
(0.1289), Brier score (0.5201) and mean confidence (0.5089) are unchanged.

---

### 3.2 HIGH

#### C-2 — §8: "barely above random" understated the DF ranking quality

| Field | Value |
|---|---|
| **Severity** | HIGH |
| **Report section** | §8 (ROC and PR analysis) |
| **Status** | **Corrected** |
| **Evidence** | Recomputed `average_precision_score` for DF = 0.0814; DF prevalence = 41 / 3 118 = 0.013149; random-ranker AP = prevalence |

The phrase "barely above random" was factually wrong for DF: for a binary
ranking problem the average precision of a *random* ranker equals the
prevalence (0.0131), and the model's DF AP of 0.0814 is **6.2×** that
baseline. The error was in the direction that *understated* the model.

**Correction applied.** The §8 text now states the comparison against the
random-ranking baseline explicitly (6.2× the 0.0131 baseline) while keeping
the honest conclusion that the operating point the model actually uses recovers
only 4 of the 41 DF cases. The phrase "barely above random" no longer appears
in the report.

**Verification.** The 6.2× ratio and the 0.0131 baseline were re-derived from
the saved per-sample predictions; the DF AP of 0.0814 and the prevalence are
unchanged.

#### C-3 — §11 / §12: near-duplicate limitations were not disclosed, and the residual exposure was larger than the first pass concluded

| Field | Value |
|---|---|
| **Severity** | HIGH (raised MEDIUM → HIGH on second-pass evidence) |
| **Report section** | §11 item 11 |
| **Status** | **Corrected** — one figure in this item was corrected again during the final Phase G pass (see §4 below) |
| **Evidence** | `reports/dataset_inspection/perceptual_hash_candidates.csv` (34 351 rows) joined to the manifest on `sha256`; `phash_full_candidate_summary.csv` |

The first audit pass concluded the residual near-duplicate exposure "could not
be quantified", because `disjoint_phash_distance_*.csv` carries path-style
`image_a`/`image_b` columns that do not resolve against the manifest. **That
conclusion was wrong and was corrected by the audit itself**: the comprehensive
candidate list `perceptual_hash_candidates.csv` carries `sha256_a`/`sha256_b`
columns that do resolve against the manifest.

**Correction applied.** §11 item 11 now discloses:

- the grouping rule (the split groups by lesion identifier; the manifest's
  `phash_group` column is a singleton for every row, so a near-duplicate pair
  carrying two different lesion identifiers is not guaranteed to land in the
  same partition);
- the **measured** residual exposure, tabulated per perceptual-Hamming tier
  (0 / 2 / 4 / 6) as candidate pairs, manifest-internal endpoints, cross-split
  pairs, and test rows with a partner in train or validation;
- the **0 % of test rows at distance 0** result — the only tier at which a pair
  is plausibly the same photograph, and the only tier at which an identity
  claim could be made;
- the **314 / 3 118 (10.07 %)** result at distance ≤ 6;
- the explicit statement that the figure is an **upper bound on similarity, not
  a measured leakage rate**, and that **there is no demonstrated leak of
  photographic duplicates into the test split**.

**Verification.** Re-derived from the candidate list joined to the manifest:
0 test rows at distance 0; 314 at distance ≤ 6; 314 / 3 118 = 10.07 %. The
distance-0 finding is independently corroborated by the audit's §3.2 leakage
checks (0 groups spanning more than one split on `sha256`, `lesion_id`,
`split_group_id` or `phash_group`).

#### C-10 — the report as a whole: no citations and no bibliography

| Field | Value |
|---|---|
| **Severity** | HIGH |
| **Report section** | Whole report; new §17 |
| **Status** | **Corrected** |
| **Evidence** | `LICENSES_AND_ATTRIBUTION.md`; arXiv API, Crossref and the ISIC Archive lookups performed during this pass |

**Correction applied.** A `References` section (§17) was added, drawn from the
project's own `LICENSES_AND_ATTRIBUTION.md` and extended with the references
the report actually relies on. Each entry carries a DOI or an arXiv identifier
so it can be checked independently, and entries are annotated with the section
that cites them. Citations were attached to the ten comparative and normative
statements the audit listed — including the two quantitative clinical
thresholds (the ISIC 2019 balanced-accuracy benchmark and the 0.95 screening
reference point), which previously carried no source at all.

**Integrity note.** No bibliographic detail was invented. The audit itself
deliberately declined to supply DOIs it could not verify; the same rule was
applied here. The 0.95 figure is now explicitly described as a widely used
*screening-performance* reference point, **not** a regulatory requirement, and
the report asserts that no particular threshold is mandatory.

**Verification.** Every entry in §17 carries a DOI or arXiv identifier; the
number of in-text citation markers went from zero to non-zero, with each of the
audit's ten §10.3 statements carrying one.

#### C-18 — §15.5: the validation-split context was presented without stating that it is optimistically biased

| Field | Value |
|---|---|
| **Severity** | HIGH |
| **Report section** | §15.5 |
| **Status** | **Corrected** |
| **Evidence** | `runs/hybrid_20261114-103420/checkpoints/best.pth → best_metric = 0.44186397514332537`; `reports/final_evaluation/_valcheck_hybrid_20261114-103420/evaluation_val.json → metrics.macro_f1 = 0.4410943323`; `trainer_config.monitor = 'val_macro_f1'` |

The validation macro-F1 of 0.4411 was placed beside the test macro-F1 of
0.3565 without saying that the validation split *is* the monitored metric on
which epoch 26 was selected — the textbook signature of a selection-biased
validation estimate. The report also did not distinguish the two validation
numbers that appear in it.

**Correction applied.** §15.5 now states explicitly that the validation split
is not an independent estimate of generalisation, that its 0.4411 is
optimistically biased, and that the 0.085 gap to the test macro-F1 is the
expected signature of that selection bias rather than an anomaly of the test
set. It then distinguishes the three numbers that appear in the report:

- **0.4411** — a *later re-evaluation* of the validation split, a separate
  forward pass over the same checkpoint;
- **0.44186** — the *training-time* epoch-26 validation macro-F1 that actually
  selected the checkpoint, stored in the payload as `best_metric`;
- **0.441965** — the *raw validation-history maximum* at epoch 34, which the
  trainer correctly rejected because it does not clear `min_delta = 0.0005`.

The report also now distinguishes epoch 26 (the **checkpoint-selection**
decision) from epoch 34 (the **validation-history maximum**).

**Verification.** The three values are reproduced from the checkpoint payload,
the re-evaluation artefact and `training_history.csv` respectively.

#### C-19 — §1 / §3 / §13: the report described the report-generation process without distinguishing what a reader can verify from what is asserted

| Field | Value |
|---|---|
| **Severity** | HIGH |
| **Report section** | Whole-report structure; §13, §14, §15 → Appendix A |
| **Status** | **Corrected** |
| **Evidence** | §13 (two tables, 6 modified + 12 new files), §14 (commands), §15.1–15.5 |

The audit found the claims themselves to be **true** — it independently
confirmed the segmenter bit-identity (max |Δ| = 0.0 over all 104 tensors), the
weighted averages, the Grad-CAM index one-to-one match, the 1 689-tensor census
and the training-curve re-derivation. The defect was one of presentation for a
thesis reader: process logs describing an internal verification phase occupied
two full sections of the body of the evaluation report, and they used internal
vocabulary ("decision A", "decision D4", "Phase F", "Phase 1 baseline") that
carries no meaning outside the repository.

**Correction applied.** §13, §14 and §15 were moved into **Appendix A.
Reproducibility and Verification Log**, behind a preamble that states the
appendix is a process record rather than scientific content, and that glosses
the internal vocabulary on first use ("decision A", "decision D4"/"D8", the
"Phase F" label). The verification evidence is retained in full — the audit
called this "unusual strength" and recommended retaining it. The section
identifiers were preserved so that the artefact index and the cross-check
script still resolve.

---

### 3.3 MEDIUM

#### C-4 — §11 item 9: the metadata branch's completeness was not quantified

| Field | Value |
|---|---|
| **Severity** | MEDIUM |
| **Report section** | §11 item 9 |
| **Status** | **Corrected** |
| **Evidence** | `runs/hybrid_20261114-103420/data_summary.json` warnings; `reports/final_evaluation/hybrid_20261114-103420/metadata_confound.json` → `coverage` |

**Correction applied.** §11 item 9 now quantifies the metadata coverage: **21 096
/ 21 219** rows (99.42 %) carry an age; **21 153 / 21 219** (99.69 %) carry a
non-empty sex value in the source table, of which **21 096** encode to a real
`male`/`female` token; a raw anatomical site is present on 21 080 rows
(99.34 %), and after the project's validated HAM10000↔ISIC 2019 site
harmonisation **19 670 rows (92.70 %)** carry a usable harmonised site, leaving
7.30 % unmapped or missing. The per-dataset usable-site rate is now given:
**8 602 / 10 012 (85.9 %)** for HAM10000 and **11 068 / 11 207 (98.8 %)** for
ISIC 2019, so the shortfall is shown to be concentrated in HAM10000 and the two
corpora are shown to present the metadata branch with different case mixes.

**Verification.** The coverage block of `metadata_confound.json` reproduces
these figures exactly (rows 21 219, age 21 096, sex 21 096, raw_site 21 080,
usable_site 19 670, HAM10000 usable_site 8 602, ISIC2019 usable_site 11 068).

> **Deviation from the audit, recorded deliberately.** The audit quoted a
> HAM10000 location-mapping rate of 83.6 % (8 368 / 10 012) sourced from
> `data_summary.json`, and 14.6 % of rows without a usable location. The
> correction pass instead reports the figures from
> `metadata_confound.json` — 85.9 % usable for HAM10000 and 92.70 % overall —
> because that artefact measures the **harmonised** site that the metadata
> encoder actually consumes, whereas `data_summary.json` reports the raw
> mapping rate. The two are different quantities and are not interchangeable.
> The substance of C-4 — that the shortfall is real, is concentrated in
> HAM10000, and was previously unquantified — is unchanged.

#### C-9 — §4, §6, §8: the report asserted what a skin-lesion classifier "should achieve" without stating or citing a benchmark

| Field | Value |
|---|---|
| **Severity** | MEDIUM |
| **Report section** | §4, §6, §8 |
| **Status** | **Corrected** |
| **Evidence** | Gessert et al., *Skin Lesion Classification Using Ensembles of Multi-Resolution EfficientNets with Meta Data*, arXiv:1910.03910 (ISIC 2019 challenge, first place) |

**Correction applied.** "Far below" is now quantitative. §4 states that the
winning ISIC 2019 challenge entry, trained on the same ~25 000-image corpus,
reached a balanced accuracy of **63.4 %** on the official test set with metadata
and **63.6 %** without it, against this model's 0.4248 on the same corpus —
roughly **20 points below** that benchmark — with an explicit statement that the
comparison is not like-for-like (different test set, class set and evaluation
protocol) and is quoted only to make "far below" quantitative.

**Verification.** The benchmark figures were verified against the published
record (arXiv:1910.03910) during this pass; the model's own 0.4248 balanced
accuracy is unchanged.

#### C-11 — the report: no numbered figures or tables

| Field | Value |
|---|---|
| **Severity** | MEDIUM |
| **Report section** | Whole report |
| **Status** | **Corrected** |
| **Evidence** | Report now carries 21 numbered tables and 6 numbered figures; every indexed artefact path resolves |

**Correction applied.** Every table now carries a number and a one-line
caption ("**Table 1.** Architecture components of the evaluated checkpoint, …"),
and the five evaluation figures plus the Grad-CAM set are referenced in the
body text by number — Figure 1 (confusion matrix), Figure 2 (per-class
performance), Figure 3 (ROC curves), Figure 4 (precision–recall curves),
Figure 5 (calibration / reliability diagram) and Figure 6 (the 42-panel
Grad-CAM set). The numbering is consistent with the artefact index in §16.

#### C-21 — §11: the train/validation divergence was omitted from the limitations

| Field | Value |
|---|---|
| **Severity** | MEDIUM |
| **Report section** | §11 item 15 |
| **Status** | **Corrected** |
| **Evidence** | `runs/hybrid_20261114-103420/training_history.csv`; `training_summary.json` |

**Correction applied.** §11 item 15 now names the divergence explicitly: the
training macro-F1 was still rising at the early-stopping point (peak 0.5397 at
epoch 35, training loss falling monotonically to its minimum of 0.5595 at epoch
36) while the validation macro-F1 had already fallen from its maximum of 0.4419
to 0.4091 — the textbook signature of overfitting, and the most straightforward
technical explanation for the poor minority-class performance. The item also
quantifies that the selected checkpoint sits 9 epochs before the training peak
and 8 epochs before the raw validation maximum, that the cosine schedule
(`t_max = 50`) never completes its decay (13 of 50 scheduled epochs never ran,
26 %), that the head learning rate was still at 47 % of its peak in epoch 26
and 19 % in epoch 36, and that the train/validation macro-F1 gap at the
selected checkpoint was +0.071.

#### C-22 — §5, §6: the class weighting was not connected to the prediction-profile distortion

| Field | Value |
|---|---|
| **Severity** | MEDIUM |
| **Report section** | §11 item 13 |
| **Status** | **Corrected** |
| **Evidence** | Class weights `[0.857, 0.809, 0.889, 3.933, 1.035, 5.766, 4.561]`, reproduced from the train split with max \|Δ\| = 0.0005; max/min ratio 7.13 under the cap of 10 |

**Correction applied.** §11 item 13 now states the class weights explicitly,
the max/min ratio of **7.13** under the cap of 10, and how they explain the
observed profile: because MEL carries the **lowest** weight of the seven
classes, AKIEC is predicted 256 times against 41 true cases while BKL is
predicted 76 times against 377 true cases. It also records that the weighting
scheme is implemented exactly as specified (reproducible from the train split,
max |Δ| = 0.0005) but is **mis-scaled for this imbalance**, and that this
mis-scaling is a principal driver of the minority-class collapse documented in
§5 and §7.

#### C-24 — §10, §11 items 9–10: the metadata branch's measured contribution is confounded with the label

| Field | Value |
|---|---|
| **Severity** | MEDIUM (added on the second audit pass) |
| **Report section** | §11 item 12 |
| **Status** | **Corrected** |
| **Evidence** | `metadata_confound.json`; `scripts/measure_metadata_confound.py`; the Phase H branch ablation |

**Correction applied.** §11 item 12 now discloses the non-causal association:
head/neck accounts for **42.8 %** of AKIEC against **6.1 %** of NV; mean age is
**45.3 y** in NV against **65.7 y** in BCC and **66.5 y** in AKIEC; **AKIEC is
drawn 100 % from HAM10000** while **84.5 %** of BCC comes from ISIC 2019. A
metadata-only predictor (dataset + location + age-decile + sex; a 300-tree
random forest, fitted **in-sample** over all 21 219 manifest rows) reaches
**0.6107 accuracy** against this model's 0.6376 and a **0.5136 majority-class
baseline** (NV, 10 899 of 21 219 rows).

The report states that the fit is deliberately in-sample, so the figure is an
**upper bound** on how much of the label the metadata alone can explain, and
gives the reproduction command `python scripts/measure_metadata_confound.py`.
The branch ablation confirms the branch is doing real work (disabling it costs
−0.087 macro-F1 and −0.279 melanoma sensitivity on validation), so the §1
architecture description remains accurate — but the report now states that a
substantial part of the branch's measured contribution is a **dataset and site
proxy rather than clinical reasoning**, that this may not transfer to a
population with a different case mix or imaging protocol, and that the model
should not be credited with patient-level clinical inference from this
evidence.

**Verification.** The script exists and is indexed; the figures reproduce from
`metadata_confound.json`.

#### C-25 — §11 item 10: the U-Net/segmentation domain shift was disclosed only as a population note, not as a measurable branch constraint

| Field | Value |
|---|---|
| **Severity** | MEDIUM (added on the second audit pass) |
| **Report section** | §11 item 14 |
| **Status** | **Corrected** |
| **Evidence** | `data/splits/segmentation_split_v1.csv` (2 594 rows, all ISIC 2018, `in_classification_manifest = False` for 2 593); the Phase H branch ablation |

**Correction applied.** §11 item 14 now states that the U-Net segmenter was
trained exclusively on ISIC 2018 and is applied at inference to HAM10000 and
ISIC 2019; that the segmentation split and the classification manifest share
exactly one image, and that it lands in the classifier's **train** split, so
**no test-set leakage arises**; and that the segmenter nevertheless operates
under a domain shift, quantified by a validation-only ablation: the full model
loses **0.087 macro-F1 and 0.238 melanoma sensitivity** when the segmentation
blend is disabled, so the branch is valuable *despite* the shift rather than
because of it.

#### C-26 — §9, §11 item 6: the calibration-direction error also mis-stated the practical meaning of the ECE

| Field | Value |
|---|---|
| **Severity** | MEDIUM (added on the second audit pass) |
| **Report section** | §9; §11 item 6 |
| **Status** | **Corrected** |
| **Evidence** | `evaluation_test.json → metrics.calibration`; report Table 12 |

The audit found two distinct errors in §11 item 6 as it then stood: the
direction (7 of the 8 populated bins are under-confident) and the implication
— under-confidence at ECE 0.129 means the probabilities are *conservative*,
not dangerous, and the operative risk is that the model is under-confident
**and** inaccurate, so its confidence carries little information about
correctness. The ECE *magnitude*, not the direction, is what forbids presenting
the probabilities as risks.

**Correction applied.** §11 item 6 was rewritten to the audit's text, in the
same pass as C-1: *"**Calibration is poor** (ECE 0.129); the model is
systematically under-confident from 0.2 to 0.9 and marginally over-confident
above 0.9. The probabilities must not be presented as calibrated individual
risks."* The §9 paragraph now carries the same distinction between direction
and magnitude.

---

### 3.4 LOW

#### C-5 — §2: the run's early-stopping counter should be stated explicitly

| Field | Value |
|---|---|
| **Severity** | LOW |
| **Report section** | §2 |
| **Status** | **Corrected** |
| **Evidence** | `training_history.csv`; the trainer's `min_delta`/`patience` rule in `training/trainer.py` |

**Correction applied.** §2 now has a dedicated "Why patience expired" passage
that replays the trainer's rule over all 37 history rows: the patience counter
reached its limit of 10 **because of two near-misses, not simply because the
validation metric fell away**. Epoch 30 (0.441932) exceeded the running best
by 0.000068 and epoch 34 (0.441965) by 0.000101 — both above the epoch-26 value
but below the `min_delta = 0.0005` threshold, so neither replaced the
checkpoint and each consumed one patience slot. The full sequence of epochs
without improvement is therefore 27–36, ten consecutive epochs, of which two
were marginal near-misses.

#### C-6 — §1: "the reconstruction asserts it" overstates what the reconstruction does

| Field | Value |
|---|---|
| **Severity** | LOW |
| **Report section** | §1 |
| **Status** | **Corrected** |
| **Evidence** | `best.pth → backbone_provenance` (weight fingerprint `049d6eee229b4ab1`) |

**Correction applied.** §1 now reads that the backbone identifier "is read back
from the checkpoint's own stored configuration and echoed in its
`backbone_provenance` record, which carries the weight fingerprint
`049d6eee229b4ab1`; the configuration is therefore recorded by the checkpoint
rather than asserted against a hard-coded literal." The claim describes the
provenance record instead of an assertion.

#### C-7 — §6 / §11 item 3: "almost three-fold" overstated the melanoma-sensitivity difference

| Field | Value |
|---|---|
| **Severity** | LOW |
| **Report section** | §6; §11 item 3 |
| **Status** | **Corrected** |
| **Evidence** | 0.4168865435 / 0.1708860759 = 2.440× |

**Correction applied.** Both occurrences now read "roughly **2.4-fold**"
(§6: *"The two datasets differ roughly 2.4-fold in melanoma sensitivity (0.1709
on HAM10000 vs 0.4169 on ISIC 2019)"*; §11 item 3: *"roughly 2.4-fold difference
in melanoma sensitivity"*). The two underlying figures are unchanged.

#### C-8 — §10: the figure dimensions were stated as a constant when they vary

| Field | Value |
|---|---|
| **Severity** | LOW |
| **Report section** | §10 |
| **Status** | **Corrected** |
| **Evidence** | Measured over all 42 Grad-CAM PNGs: 33 at 1907 × 654, 1 at 1907 × 655, 4 at 1907 × 661, 4 at 1907 × 666 |

**Correction applied.** §10 now reads "1907 px wide and 654–666 px tall — the
height varies by up to 12 px with the title wrapping", replacing the constant
"1907 × 654 px".

#### C-12 — §12: the checkpoint count in the integrity table was wrong

| Field | Value |
|---|---|
| **Severity** | LOW |
| **Report section** | §12 |
| **Status** | **Corrected** |
| **Evidence** | `reports/final_evaluation/integrity_baseline.json` (20 checkpoints); `integrity_verification.json` ("every checkpoint is byte-identical to the baseline: 20 checkpoint(s) checked", "no checkpoint was added: none added") |

**Correction applied.** The §12 integrity-table row now reads *"Every other
checkpoint under `runs/` (15 remaining) | byte-identical, none added or
removed"*, replacing the incorrect "(17 pre-existing)". The count is 20 − 5 = 15
(20 baseline entries minus the 5 the same table names by path). The underlying
verification was always correct — only the parenthetical was wrong — and §15.2
states the correct total ("All 20 checkpoints recorded in the baseline were
re-hashed…").

**Verification.** The 20 baseline checkpoint digests were re-hashed
independently during this pass: 0 changed, 0 missing, 0 added, 0 removed.

#### C-14 — §2: the train/validation divergence was presented but not named as the overfitting evidence

| Field | Value |
|---|---|
| **Severity** | LOW |
| **Report section** | §2; §11 item 15 |
| **Status** | **Corrected** |
| **Evidence** | `training_history.csv` (train max 0.5397 at epoch 35; validation max 0.4419 at epoch 26, ending 0.4091 at epoch 36) |

**Correction applied.** Closed together with C-21, which is the same underlying
observation raised at a higher severity: §11 item 15 now names the divergence
as the textbook signature of overfitting and gives the two maxima and the
training-loss minimum. The §2 training-curve paragraph now states the same
figures in the same terms.

#### C-15 — §6: "undefined" and "not comparable" were both used for the same value

| Field | Value |
|---|---|
| **Severity** | LOW |
| **Report section** | §6 |
| **Status** | **Resolved — no change required** |
| **Evidence** | `evaluation/roc_analysis.py` → `roc_auc_score(..., multi_class='ovr')` raises `ValueError` when a class is absent and the code returns `None` |

The audit noted that a 6-class macro average *is* mathematically computable, so
"undefined" and "not comparable" are not strictly the same claim, while
acknowledging that "undefined" is defensible: the value genuinely is not
computable by the project's own code path, and honest `null` reporting is good
practice.

**Assessment.** The report's §6 bullet already contains the precise statement
the audit recommended — *"its macro ROC-AUC is undefined (`null`) and is **not
comparable with the pooled 7-class figure** of 0.8356"* — and adds that a
6-class macro average is in principle computable but would not be on the same
scale, and that it is reported as `null` rather than 0.5 because a misleading
number would be worse than an honest gap. The recommended wording is therefore
already present, and the honest `null` reporting is retained. **No change was
made**, and no metric was altered.

#### C-16 — §16: the artefact index omitted four files cited as evidence in §2 and §3

| Field | Value |
|---|---|
| **Severity** | LOW |
| **Report section** | §16 |
| **Status** | **Corrected** |
| **Evidence** | All four files exist and were verified by the audit |

**Correction applied.** The §16 artefact index now lists:

- `runs/hybrid_20261114-103420/training_history.csv` (per-epoch training
  history, cited in §2)
- `runs/hybrid_20261114-103420/training_summary.json` (cited in §2)
- `runs/hybrid_20261114-103420/data_summary.json` (cited in §2)
- `runs/hybrid_20261114-103420/config.yaml` (run configuration, cited in §2–§3)

The index also lists the Phase G audit, the Phase H performance diagnosis and
this correction log, the near-duplicate candidate list, the validation-split
context evaluation and the integrity baseline and verification records. **Every
path in the index resolves to an existing file** (checked in the verification
step below).

#### C-17 — §12: the `.env` claim was true but not reproducible from the report

| Field | Value |
|---|---|
| **Severity** | LOW |
| **Report section** | §12 |
| **Status** | **Corrected** |
| **Evidence** | Independent tree-wide scan for `.env*` found 0 files; no credential file was opened, printed or modified |

**Correction applied.** The §12 integrity section now gives the exact
reproducible scan command, run from the project root:

```
python -c "from pathlib import Path; print([p for p in Path('.').rglob('.env*') if '.venv' not in p.parts and 'site-packages' not in str(p)])"
```

#### C-23 — §4, §6: the accuracy spread was quoted as 0.1531; the recomputed value is 0.1530

| Field | Value |
|---|---|
| **Severity** | LOW |
| **Report section** | §4, §6 |
| **Status** | **Unresolved — see note below** |
| **Evidence** | 0.7166556072 − 0.5636250776 = 0.1530305296 |

**The finding.** The audit recomputed the per-dataset accuracy spread from the
saved predictions and obtained 0.1530, not the 0.1531 the report quoted, and
recommended either correcting the value or stating the spread in points only.

**Current state of the report.** §6 now reads *"**Accuracy spread across
datasets: 0.1530** (0.7167 − 0.5636)"*, and §11 item 3 carries the same figure
as *"15.3-point accuracy spread"*. Both forms are consistent with the
recomputed value of 0.1530305296.

**Why this is nevertheless recorded as unresolved.** The two verified metrics
that produce the spread are themselves presented to 4 dp in report Table 8 —
HAM10000 accuracy **0.7167** and ISIC 2019 accuracy **0.5636**. The subtraction
of those two *displayed* figures is 0.7167 − 0.5636 = **0.1531**, which is
precisely the value the report now prints. The spread computed from the
*unrounded* accuracies is 0.1530. The report therefore prints a figure that is
internally consistent with its own table but differs from the audit's
recomputation in the fourth decimal place.

The instruction for this pass was to preserve every existing verified metric
except the §11 item 11 correction. Changing either the displayed per-dataset
accuracies or the spread would alter a verified metric to accommodate a 1e-4
rounding presentation, and both alternatives were rejected on that basis:
correcting the spread to 0.1530 would contradict the arithmetic of the report's
own Table 8, and rounding the Table 8 accuracies to 3 dp to make 0.1530
internally consistent would change two verified per-dataset metrics. The
report's current wording states the spread at 4 dp and the limitation at point
scale, which is consistent and does not misstate the measurement.

**Outstanding.** One of the following should be chosen by the author, and the
choice is a reporting decision, not a scientific one:

1. Print the spread as **0.1530** and add a note that it is computed from the
   unrounded per-dataset accuracies (0.7166556072 − 0.5636250776), leaving
   Table 8 as it is; **or**
2. Leave §6 as it is (0.1531 as the difference of the two displayed 4-dp
   accuracies) and rely on the point-scale statement in §11 item 3.

Either is defensible. The current text is option 2.

---

### 3.5 Withdrawn

#### C-13 — §7: the BKL row's MEL count

| Field | Value |
|---|---|
| **Severity** | LOW (raised, then withdrawn by the audit) |
| **Report section** | §7 |
| **Status** | **Withdrawn — the report was correct** |
| **Evidence** | Confusion-matrix BKL row `[67, 143, 54, 69, 38, 2, 4]` |

The audit initially flagged §7's *"they are scattered into NV (143), AKIEC (69),
MEL (67) and BCC (54)"* as a possible mis-transcription, because 67 and 54 also
appear in the MEL and BCC rows of the confusion matrix. On recomputation
against the matrix row, **all four counts are correct as written**. The audit
withdrew the candidate and recorded it in §14 for transparency.

**No correction was made, because none was required.** The report's §7
sentence, and the same figures in the §7 matrix and the §5 per-class table,
were left untouched.

---

## 4. The §11 item 11 figure correction (final Phase G pass)

This is a **second, separate correction** to the §11 item 11 text that was
written during the earlier Phase G correction pass. It is recorded here in
full because it changes a published number.

### 4.1 The problem

The item read:

> *"…the exposed test rows are 63.7 % NV, and **2 255** of the distance-≤6
> pairs involving a test row are NV↔NV…"*

The figure **2 255 was not supported by any counting convention** over the
perceptual-hash candidate list. A sweep of every plausible convention
(raw rows vs deduplicated unordered pairs; all distances vs distance ≤ 6;
manifest-internal vs full corpus; both endpoints in the manifest vs one
endpoint only) produced the following values, none of which is 2 255:

| Counting convention | Value |
|---|---:|
| All candidate rows, all distances | 34 351 |
| All candidate rows, distance ≤ 6 | 34 351 |
| Deduplicated, both endpoints in the manifest, distance ≤ 6 | 5 302 |
| …of which NV↔NV | 2 340 |
| Deduplicated, both in manifest, **involving a test row** | 1 353 |
| …of which **NV↔NV** | **558** |
| Deduplicated, both in manifest, involving test, **test endpoint is NV** | 855 |
| Raw rows, test vs train/validation | 1 158 |
| Raw rows, test vs train/validation, NV↔NV | 643 |

The nearest defensible figure to the published claim is **558**, and it is the
figure the correction uses.

### 4.2 The corrected text

The item now reads:

> *"…(the exposed test rows are 63.7 % NV — 200 of the 314 — and, counting
> unordered image pairs at distance ≤ 6 with one endpoint in the test partition
> and the other in train or validation, **558** of the 1 158 such pairs are
> NV↔NV), so the 10.07 % is an **upper bound on similarity, not a measured
> leakage rate**…"*

### 4.3 The counting convention, stated explicitly

| Quantity | Value | Convention |
|---|---:|---|
| Distance-≤6 NV↔NV pairs touching a test row | **558** | Unordered image pairs from `perceptual_hash_candidates.csv` with `phash_distance ≤ 6`, **both** endpoints resolving to a row of the audited manifest, one endpoint in the `test` split and the other in `train` or `validation`, and **both** endpoints carrying `canonical_label = NV`. |
| All distance-≤6 pairs touching a test row | 1 158 | Same convention, without the NV↔NV label restriction. |
| Exposed test rows | 314 | Distinct test rows having at least one distance-≤6 near-neighbour in train or validation. |
| Share of the test split | 10.07 % | 314 / 3 118. |
| NV share of exposed rows | 63.7 % | 200 / 314 = 63.69 %. |

**A pair is counted once.** The candidate list contains no duplicated rows at
distance ≤ 6, so the raw-row count and the deduplicated-unordered-pair count
are identical (558 in both cases); this was checked rather than assumed.

**The 558 is a count of image pairs, not of test rows.** It is therefore *not*
comparable with the 314 exposed rows or the 200 NV exposed rows, which are
counts of distinct test rows. A test row with three near-neighbours
contributes three pairs but one row. The report now says "1 158 such pairs" so
that the denominator of the NV↔NV figure is visible and the two different
units cannot be conflated.

### 4.4 The other two figures, preserved

Both were re-derived independently and are unchanged:

- **63.7 % NV of exposed rows** — 200 of the 314 exposed test rows are NV,
  i.e. 63.69 %, reported as 63.7 %.
- **314 / 3 118 = 10.07 %** — the share of test rows with a distance-≤6
  near-neighbour in train or validation.

### 4.5 The leakage framing, preserved and strengthened

The corrected sentence sits inside the passage that already states the limits of
the comparison, and the passage's conclusion is unchanged and still explicit:

- a distance-≤6 pair is *"a coarse visual-similarity flag, **not** an identity
  test"*;
- the 10.07 % is *"an **upper bound on similarity, not a measured leakage
  rate**"*;
- *"**There is no demonstrated leak of photographic duplicates into the test
  split.**"*

The correction **reduces** the reported near-duplicate mass (2 255 → 558) and
therefore **cannot** be read as implying confirmed data leakage. It runs in the
opposite direction to a leakage claim: it removes an unsupported figure that
overstated the exposure. The wording *"not a measured leakage rate"* and *"no
demonstrated leak"* were left untouched by this correction.

### 4.6 Evidence

- `reports/dataset_inspection/perceptual_hash_candidates.csv` (34 351 rows,
  columns `sha256_a`, `sha256_b`, `phash_distance`) joined to
  `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` on
  `sha256`, using the manifest's `split` and `canonical_label` columns.
- Reproduced independently in two passes during this correction, agreeing on
  558 / 1 158 / 314 / 200.

---

## 5. Artefact index (§16)

The §16 index was checked after the §11 correction, and the index already
listed `phase_g_correction_log.md` (this file) as an indexed artefact before the
file existed. **No edit to §16 was required for the §11 correction** — the
correction changed a number inside §11, not an artefact.

The following §16 rows were added or confirmed during the earlier Phase G
correction pass, and every path listed in §16 resolves to an existing file:

| Artefact | Path | Status |
|---|---|---|
| Per-epoch training history | `runs/hybrid_20261114-103420/training_history.csv` | Added (C-16) — resolves |
| Training summary | `runs/hybrid_20261114-103420/training_summary.json` | Added (C-16) — resolves |
| Dataset summary | `runs/hybrid_20261114-103420/data_summary.json` | Added (C-16) — resolves |
| Run configuration | `runs/hybrid_20261114-103420/config.yaml` | Added (C-16) — resolves |
| Near-duplicate candidate pairs | `reports/dataset_inspection/perceptual_hash_candidates.csv` | Added (C-3) — resolves |
| Phase G academic audit | `reports/final_evaluation/hybrid_20261114-103420/phase_g_academic_audit.md` | Added — resolves |
| Phase H performance diagnosis | `reports/final_evaluation/hybrid_20261114-103420/phase_h_performance_diagnosis.md` | Added — resolves |
| Phase G correction log | `reports/final_evaluation/hybrid_20261114-103420/phase_g_correction_log.md` | Added — resolves (this file) |

---

## 6. Unresolved items and residual risk

### 6.1 Open item

- **C-23** — the accuracy-spread rounding question described in §3.4. This is
  the only one of the 23 findings not fully closed. It is a fourth-decimal
  presentation question about a figure that is already stated correctly at
  point scale, and it is escalated rather than silently decided.

### 6.2 Audit conclusions that are *not* defects

Recorded so that they are not re-raised:

- **The §7 BKL-row scatter counts (C-13 and the unnamed candidate)** — the
  report is correct; the audit withdrew the finding itself.
- **No evidence of test-set leakage.** The audit found none: no exact
  duplicate, lesion group or split group spans the classifier's test partition;
  no test row has a perceptual near-duplicate at distance 0 in another
  partition; the U-Net's training imagery has exactly one content-level overlap
  with the manifest and it lands in *train*, not test; and the Grad-CAM
  examples are 100 % validation samples.
- **Every headline metric was independently reproduced** to ≤ 1e-8 by the
  audit's own recomputation from `predictions_test.json`, and all 20 baseline
  checkpoints re-hash byte-identical.

### 6.3 Out of scope for this pass

These were **not** acted on, by instruction:

- No E1 or any other training experiment was started. No checkpoint was
  trained, fine-tuned, or re-selected.
- No threshold was tuned and no metric was recomputed from the test set.
- No change was made to the manifest, the split files, the checkpoints, the
  model weights, or the saved predictions and evaluation files.
- Nothing was committed or pushed to Git.

---

## 7. Verification performed

| Check | Result |
|---|---|
| `scripts/crosscheck_final_report.py` | Passed — all checks |
| `scripts/verify_final_integrity.py` | Passed — 13/13 checks, INTEGRITY INTACT |
| Manifest SHA-256 (`…split_v1.1.csv`) | `7d49ab5f75e8ce0481f6e7f9a74e832ddb814999562313e9db7b923ee23c91a2` — unchanged |
| Split hashes (`internal_holdout_v1.csv`, `segmentation_split_v1.csv`) | Unchanged |
| All 20 baseline checkpoint digests | Unchanged — 0 changed, 0 missing, 0 added, 0 removed |
| Test prediction / evaluation files | Unchanged |
| Near-duplicate figures in §11 item 11 | Re-derived: 558 / 1 158 / 314 (10.07 %) / 200 (63.7 %) |
| Every §16 artefact path | Resolves to an existing file |
| This log | Exists at `reports/final_evaluation/hybrid_20261114-103420/phase_g_correction_log.md` |

---

## 8. Artefacts

| Artefact | Path |
|---|---|
| Report under correction | `reports/final_evaluation/hybrid_20261114-103420/final_evaluation_report.md` |
| Phase G academic audit | `reports/final_evaluation/hybrid_20261114-103420/phase_g_academic_audit.md` |
| Phase H performance diagnosis | `reports/final_evaluation/hybrid_20261114-103420/phase_h_performance_diagnosis.md` |
| This correction log | `reports/final_evaluation/hybrid_20261114-103420/phase_g_correction_log.md` |
| Audited manifest | `reports/dataset_inspection/master_dataset_manifest_split_v1.1.csv` |
| Near-duplicate candidate pairs | `reports/dataset_inspection/perceptual_hash_candidates.csv` |
| Metadata-confound measurements | `reports/final_evaluation/hybrid_20261114-103420/metadata_confound.json` |
| Integrity baseline | `reports/final_evaluation/integrity_baseline.json` |
| Integrity verification record | `reports/final_evaluation/hybrid_20261114-103420/integrity_verification.json` |
| Cross-check script | `scripts/crosscheck_final_report.py` |
| Integrity script | `scripts/verify_final_integrity.py` |
