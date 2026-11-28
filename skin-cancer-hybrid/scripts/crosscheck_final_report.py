"""Cross-check the final report's numbers against the saved artefacts.

Every headline figure quoted in ``final_evaluation_report.md`` is
re-read from ``evaluation_test.json`` and compared.  A mismatch means the
report and the artefacts disagree, which must not ship.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

OUT = ROOT / "reports" / "final_evaluation" / "hybrid_20261114-103420"

OK = True


def check(name: str, passed: bool, detail: str = "") -> None:
    global OK
    if not passed:
        OK = False
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


def main() -> int:
    report = (OUT / "final_evaluation_report.md").read_text(encoding="utf-8")
    data = json.loads((OUT / "evaluation_test.json").read_text(encoding="utf-8"))
    metrics = data["metrics"]

    print("=" * 78)
    print("CROSS-CHECK: THE REPORT AGAINST THE ARTEFACTS")
    print("=" * 78)

    # -- headline metrics ------------------------------------------------
    headline = {
        "Accuracy": metrics["accuracy"],
        "Macro-F1": metrics["macro_f1"],
        "Weighted-F1": metrics["weighted_f1"],
        "Balanced Accuracy": metrics["balanced_accuracy"],
        "Cohen's Kappa": metrics["kappa"],
        "ROC-AUC (macro OvR)": metrics["roc_auc_ovr_macro"],
    }
    for label, value in headline.items():
        quoted = f"{value:.4f}"
        check(
            f"the report quotes {label} = {quoted}",
            quoted in report,
            quoted,
        )

    # -- melanoma focus -------------------------------------------------
    focus = metrics["melanoma_focus"]
    for label, value in (
        ("sensitivity", focus["sensitivity"]),
        ("specificity", focus["specificity"]),
        ("precision", focus["precision"]),
        ("npv", focus["npv"]),
    ):
        quoted = f"{value:.4f}"
        check(
            f"the report quotes MEL {label} = {quoted}",
            quoted in report,
            quoted,
        )

    # -- per-class -------------------------------------------------------
    print()
    for name, entry in metrics["per_class"].items():
        for field in ("precision", "recall", "f1"):
            quoted = f"{entry[field]:.4f}"
            if quoted not in report:
                check(f"the report quotes {name}.{field} = {quoted}", False)
                break
        else:
            continue
        break
    else:
        check("the report quotes every per-class precision/recall/F1", True)

    # -- confusion matrix ------------------------------------------------
    matrix = metrics["confusion_matrix"]
    diagonal = sum(matrix[i][i] for i in range(len(matrix)))
    check(
        f"the diagonal of the confusion matrix is {diagonal}",
        f"{diagonal:,}".replace(",", " ") in report
        or str(diagonal) in report
        or f"{diagonal:,}" in report,
        f"{diagonal}",
    )

    # -- per-dataset -----------------------------------------------------
    for name, values in metrics["per_dataset"].items():
        quoted = f"{values['accuracy']:.4f}"
        check(
            f"the report quotes {name} accuracy = {quoted}",
            quoted in report,
            quoted,
        )

    # -- calibration -----------------------------------------------------
    calibration = metrics.get("calibration")
    check(
        "the evaluation JSON carries the calibration block",
        calibration is not None,
    )
    if calibration:
        for label, value in (
            ("ECE", calibration["ece"]),
            ("Brier", calibration["brier_score"]),
        ):
            quoted = f"{value:.4f}"
            check(
                f"the report quotes the {label} = {quoted}",
                quoted in report,
                quoted,
            )

    # -- the report must not promise 95%+ --------------------------------
    overclaiming = re.findall(
        r"9[5-9](?:\.\d+)?\s*%\s*(?:accuracy|precision|recall|F1)",
        report,
        flags=re.IGNORECASE,
    )
    check(
        "the report does not claim 95%+ accuracy",
        not overclaiming,
        f"matches: {overclaiming}" if overclaiming else "none",
    )

    # -- the required sections -------------------------------------------
    required_sections = [
        "## 1. Model architecture summary",
        "## 2. Training summary",
        "## 3. Best checkpoint details",
        "## 4. Final test metrics",
        "## 5. Per-class results",
        "## 6. Per-dataset results",
        "## 7. Confusion matrix interpretation",
        "## 8. ROC and PR analysis",
        "## 9. Calibration analysis",
        "## 10. Grad-CAM findings",
        "## 11. Known limitations",
        "## 12. Integrity verification",
        "## 13. Changed source files",
        "## 14. Exact commands used",
        "## 15. Phase F",
    ]
    missing = [s for s in required_sections if s not in report]
    check(
        "the report contains every required section",
        not missing,
        f"missing: {missing}" if missing else f"{len(required_sections)} sections",
    )

    # -- honesty about patient-level independence ------------------------
    check(
        "the report states that patient-level independence is NOT claimed",
        "No patient-level independence can be claimed" in report,
    )

    # -- the weighted averages --------------------------------------------
    # Weighted precision and weighted recall were wrong in an earlier draft:
    # the report quoted the weighted-F1 in both rows.  They are recomputed
    # here from the per-class table and must appear verbatim.
    print()
    per_class = metrics["per_class"]
    num_samples = metrics["num_samples"]
    weighted_precision = (
        sum(e["support"] * e["precision"] for e in per_class.values()) / num_samples
    )
    weighted_recall = (
        sum(e["support"] * e["recall"] for e in per_class.values()) / num_samples
    )
    weighted_f1 = (
        sum(e["support"] * e["f1"] for e in per_class.values()) / num_samples
    )
    for label, value in (
        ("Weighted Precision", weighted_precision),
        ("Weighted Recall", weighted_recall),
        ("Weighted-F1", weighted_f1),
    ):
        quoted = f"{value:.4f}"
        check(
            f"the report quotes {label} = {quoted}",
            quoted in report,
            quoted,
        )
    check(
        "the recomputed weighted-F1 equals the reported weighted_f1",
        abs(weighted_f1 - metrics["weighted_f1"]) < 1e-9,
        f"{weighted_f1:.12f} vs {metrics['weighted_f1']:.12f}",
    )
    check(
        "the weighted recall equals the plain accuracy (by construction)",
        abs(weighted_recall - metrics["accuracy"]) < 1e-12,
        f"{weighted_recall:.12f} vs {metrics['accuracy']:.12f}",
    )

    # -- the mandated class order ---------------------------------------
    check(
        "the report states the mandated class order",
        "MEL, NV, BCC, AKIEC, BKL, DF, VASC" in report,
    )

    # -- EfficientNetV2-L is not replaced --------------------------------
    check(
        "the report confirms EfficientNetV2-L",
        "tf_efficientnetv2_l.in1k" in report,
    )

    print()
    print("=" * 78)
    print(f"  OVERALL: {'ALL CHECKS PASS' if OK else 'MISMATCHES PRESENT'}")
    print("=" * 78)
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
