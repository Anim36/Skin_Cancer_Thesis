"""Apply the in-text figure references to the final evaluation report.

Each replacement is a (old, new) pair applied to the report file.  The script
is idempotent: a replacement whose ``old`` text is already absent is reported
as "already applied" and skipped, so a second run is harmless.

Run from the project root:

    python scripts/apply_figure_references.py
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = (
    ROOT
    / "reports"
    / "final_evaluation"
    / "hybrid_20261114-103420"
    / "final_evaluation_report.md"
)

REPLACEMENTS: list[tuple[str, str]] = [
    # -- §5: per-class figure ---------------------------------------------
    (
        "- The three rare classes (AKIEC, DF, VASC: 41, 41 and 28 support) have\n"
        "  per-class metrics with very wide confidence intervals; they should not be\n"
        "  interpreted as precise estimates.\n",
        "- The three rare classes (AKIEC, DF, VASC: 41, 41 and 28 support) have\n"
        "  per-class metrics with very wide confidence intervals; they should not be\n"
        "  interpreted as precise estimates.\n"
        "\n"
        "**Figure 2** (`per_class_performance_test.png`) plots the per-class\n"
        "precision, recall and F1 values of Table 7 as grouped bars, so the gap\n"
        "between the two dominant classes (NV, BCC) and the four minority classes\n"
        "(AKIEC, BKL, DF, VASC) is visible at a glance.\n",
    ),
    # -- §8: ROC and PR figures -------------------------------------------
    (
        "## 8. ROC and PR analysis\n",
        "## 8. ROC and PR analysis\n"
        "\n"
        "**Figure 3** (`curves_test_roc.png`) and **Figure 4**\n"
        "(`curves_test_pr.png`) show the one-vs-rest ROC and precision-recall\n"
        "curves of the seven classes; the per-class AUC and average-precision\n"
        "values they are read from are given in Table 10.\n",
    ),
    # -- §9: calibration figure -------------------------------------------
    (
        "## 9. Calibration analysis\n",
        "## 9. Calibration analysis\n"
        "\n"
        "**Figure 5** (`calibration_test.png`) is the reliability diagram of the\n"
        "model's confidence against its empirical accuracy; the bins it plots are\n"
        "given in Table 12.\n",
    ),
    # -- §10: Grad-CAM figure ----------------------------------------------
    (
        "## 10. Grad-CAM findings\n",
        "## 10. Grad-CAM findings\n"
        "\n"
        "**Figure 6** is the Grad-CAM example set: 42 three-panel figures (14 for\n"
        "correctly classified samples, 28 for misclassified ones, the latter\n"
        "carrying both a predicted-class and a true-class heatmap), catalogued in\n"
        "`reports/gradcam_examples/hybrid_20261114-103420/index.json`.\n",
    ),
]


def main() -> int:
    text = REPORT.read_text(encoding="utf-8")

    applied = 0
    skipped = 0
    for old, new in REPLACEMENTS:
        if old in text:
            text = text.replace(old, new, 1)
            applied += 1
        elif new.strip() in text:
            skipped += 1
        else:
            print(f"FAILED to locate:\n{old[:160]}\n")
            return 1

    REPORT.write_text(text, encoding="utf-8")
    print(f"applied {applied} replacement(s), {skipped} already present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
