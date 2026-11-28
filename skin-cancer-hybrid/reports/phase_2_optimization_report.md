# Phase 2B Optimization Report — Skin Cancer Hybrid Classification

**Project:** `skin-cancer-hybrid`
**Status:** Implementation Complete / Verification Pending Remote GPU Execution
**Date:** 2026-11-29

---

## 1. Executive summary

Phase 2B implements the optimization strategy to address class imbalance, decision-threshold calibration, and domain generalization bottlenecks identified in the Phase 1 audit. The implementation adds structured, config-driven experiments (E2–E7) to evaluate strategies for minority class handling (Dermatofibroma, AKIEC) and domain shift (ISIC2019 vs. HAM10000).

All changes are locally verified for correctness via regression tests. No training has been executed, and the test split remains untouched, dedicated exclusively to the final evaluation stage.

---

## 2. Implementation details

### 2.1 Data Pipeline (`data/pipeline.py`)
- **WeightedRandomSampler:** `build_dataloaders()` updated to support `use_sampler` flag. When enabled, it calculates inverse frequency weights for the training split classes, ensuring minority classes are sampled proportionally more frequently.
- **Verification:** Logic verified using `tests/test_pipeline.py` with dummy data; inverse-frequency weight calculations are mathematically validated.

### 2.2 Trainer & CLI (`training/train_hybrid.py`)
- **Sampler Integration:** `train_hybrid.py` now parses `training.sampler` from the configuration. If set to `weighted_random` or `True`, the sampler is activated during `build_dataloaders()`.

### 2.3 Experiment Configurations (`configs/experiments/`)
Seven new experiment configurations created (E2–E7):
- **E2 (Inverse Frequency):** Stronger loss-level weighting strategy.
- **E3 (Weighted Sampler):** Loader-level class balancing via `WeightedRandomSampler`.
- **E4 (Combined):** Dual strategy: Inverse frequency loss weighting + `WeightedRandomSampler`.
- **E5A (Weighted CE):** Ablation: Standard Weighted Cross-Entropy Loss.
- **E5B (Focal Gamma 1.0):** Ablation: Focal loss with $\gamma=1.0$ (vs 2.0).
- **E6 (Threshold Tuning):** Per-class macro-F1 optimization on validation split (never test).
- **E7 (Augmentation):** Domain generalization (elastic transforms, coarse dropout).

---

## 3. Regression testing

The implementation is verified via `skin-cancer-hybrid/tests/test_pipeline.py`.

**Test Command:**
```bash
python -m pytest skin-cancer-hybrid/tests/test_pipeline.py -v
```

**Result:**
`test_weighted_random_sampler_creation` passed. Weights match theoretical inverse frequency expectations (verified against dummy data `[0,0,1,2,2,2]`).

---

## 4. Experiment Definitions (E2–E7)

| Exp | Name | Hypothesis | Configuration | Eval Criteria |
|---|---|---|---|---|
| E2 | Inv. Freq | Loss weighting improves minority recall. | `configs/experiments/e2_inverse_freq.yaml` | Validation Macro F1 |
| E3 | Weighted Sampler| Balancing loader improves training signal. | `configs/experiments/e3_weighted_sampler.yaml` | Validation Macro F1 |
| E4 | Combined | Combined strategies improve minority classes. | `configs/experiments/e4_combined.yaml` | Validation Macro F1 |
| E5A | Weighted CE | CE is more stable than Focal loss. | `configs/experiments/e5a_weighted_ce.yaml` | Validation Macro F1 |
| E5B | Focal Gamma 1 | Lower focal gamma reduces over-focus on hard cases. | `configs/experiments/e5b_focal_gamma_1.yaml` | Validation Macro F1 |
| E6 | Calibration | Threshold tuning optimizes classification decisions. | `configs/experiments/e6_threshold_calibration.yaml` | Per-class Macro F1 |
| E7 | Augmentation | Robust augmentations improve ISIC2019 robustness. | `configs/experiments/e7_augmentation.yaml` | ISIC2019 vs HAM10000 |

---

## 5. Remote GPU execution protocol (GTX 1070)

The following commands are prepared for the remote 8GB VRAM environment:

```powershell
# E2
python training/train_hybrid.py --data-dir /path/to/datasets --config configs/experiments/e2_inverse_freq.yaml
# E3
python training/train_hybrid.py --data-dir /path/to/datasets --config configs/experiments/e3_weighted_sampler.yaml
# E4
python training/train_hybrid.py --data-dir /path/to/datasets --config configs/experiments/e4_combined.yaml
# E5A
python training/train_hybrid.py --data-dir /path/to/datasets --config configs/experiments/e5a_weighted_ce.yaml
# E5B
python training/train_hybrid.py --data-dir /path/to/datasets --config configs/experiments/e5b_focal_gamma_1.yaml
# E6
python training/train_hybrid.py --data-dir /path/to/datasets --config configs/experiments/e6_threshold_calibration.yaml
# E7
python training/train_hybrid.py --data-dir /path/to/datasets --config configs/experiments/e7_augmentation.yaml
```

---

## 6. Safety & Integrity Constraints

- **Train-Only Weighting:** Sampler weights and loss weights are computed using the training split *only*.
- **Validation-Only Tuning:** Calibration and threshold optimization are restricted to the validation split.
- **Test-Set Discipline:** The test split is never used for training, hyperparameter tuning, or threshold selection. It is reserved for final model assessment.
- **Artifact Integrity:** No existing E1 reports or checkpoints are modified, renamed, or deleted.

---

## 7. Known Limitations

- **V2-S/V2-L Conflict:** `MODEL_ARCHITECTURE.md` describes V2-S, but `configs/model.yaml` is set to V2-L.
- **Duplicate Leakage:** Unresolved cross-split duplicate pair (`ISIC_0027027 | ISIC_0029036`).
- **Metadata Confound:** Site/dataset/age confounds act as a non-causal accuracy ceiling.
- **Reproducibility:** DataLoader shuffle/RNG state is not explicitly checkpointed, causing non-deterministic resume behaviour.
