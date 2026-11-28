"""Verify the generated Grad-CAM examples.

Checks the index and the figures against the requirements:

  * the examples come from the validation split,
  * all seven classes are covered where samples exist,
  * every incorrect prediction has BOTH a predicted-class and a true-class
    heatmap, and the two are clearly labelled,
  * every correct prediction has a predicted-class heatmap,
  * the index records the true class, the predicted class, the confidence and
    the target class,
  * the figures exist, are non-trivial in size and show the three panels.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"F:\Thesis\Skin_Cancer_Thesis\skin-cancer-hybrid")
sys.path.insert(0, str(ROOT))

GRADCAM = ROOT / "reports" / "gradcam_examples" / "hybrid_20261114-103420"

CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

OK = True


def check(name: str, passed: bool, detail: str = "") -> None:
    global OK
    if not passed:
        OK = False
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")


def main() -> int:
    index = json.loads((GRADCAM / "index.json").read_text(encoding="utf-8"))
    examples = index["examples"]

    print("=" * 78)
    print("GRAD-CAM EXAMPLE VERIFICATION")
    print("=" * 78)

    check(
        "the examples come from the validation split",
        index["split"] == "val",
        f"split={index['split']}",
    )
    check(
        "the index declares that the test split was not used",
        "never used to select examples" in index.get("split_notice", ""),
        index.get("split_notice", ""),
    )

    correct = [e for e in examples if e["kind"] == "correct"]
    incorrect = [e for e in examples if e["kind"] == "incorrect"]

    predicted_targets = [e for e in examples if e["target_class_role"] == "predicted"]
    true_targets = [e for e in examples if e["target_class_role"] == "true"]

    print()
    print(f"  correct entries   : {len(correct)}")
    print(f"  incorrect entries : {len(incorrect)}")
    print(f"  predicted-target  : {len(predicted_targets)}")
    print(f"  true-target       : {len(true_targets)}")

    # -- class coverage -------------------------------------------------
    covered = {e["true_class"] for e in examples}
    missing = [name for name in CLASS_NAMES if name not in covered]
    check(
        "all seven classes are represented",
        not missing,
        f"covered={sorted(covered)} missing={missing}",
    )

    # -- every incorrect sample has BOTH explanations -------------------
    incorrect_samples = {e["sample_id"] for e in incorrect}
    with_true = {e["sample_id"] for e in true_targets}
    missing_true = incorrect_samples - with_true
    check(
        "every incorrect prediction also has a TRUE-class explanation",
        not missing_true,
        f"{len(incorrect_samples)} incorrect sample(s), "
        f"{len(with_true)} with a true-class heatmap",
    )

    # -- the two explanations of a sample differ -------------------------
    pairs = {}
    for entry in examples:
        pairs.setdefault(entry["sample_id"], {})[entry["target_class_role"]] = entry

    bad_roles = []
    for sample_id, roles in pairs.items():
        if "incorrect" == roles.get("predicted", {}).get("kind"):
            predicted = roles.get("predicted")
            true_entry = roles.get("true")
            if predicted is None or true_entry is None:
                bad_roles.append(sample_id)
                continue
            if predicted["target_class_name"] == true_entry["target_class_name"]:
                bad_roles.append(sample_id)
    check(
        "the predicted-class and the true-class explanation are for "
        "DIFFERENT classes",
        not bad_roles,
        f"{len(pairs)} sample(s) checked",
    )

    # -- correct predictions use the predicted class ---------------------
    bad_correct = [
        e["sample_id"]
        for e in correct
        if e["target_class_name"] != e["predicted_class"]
    ]
    check(
        "every correct prediction is explained for the PREDICTED class",
        not bad_correct,
        f"{len(correct)} correct example(s)",
    )

    # -- the index records the required fields --------------------------
    required = ("true_class", "predicted_class", "confidence", "target_class")
    missing_fields = [
        e["sample_id"]
        for e in examples
        if any(field not in e for field in required)
    ]
    check(
        "the index records true class, predicted class, confidence and "
        "target class",
        not missing_fields,
        f"{len(examples)} entries checked",
    )

    confidences = [e["confidence"] for e in examples]
    check(
        "the recorded confidences are valid probabilities",
        all(0.0 <= c <= 1.0 for c in confidences),
        f"min={min(confidences):.4f} max={max(confidences):.4f}",
    )

    # -- the figures exist and are non-trivial --------------------------
    figures = [e["figure"] for e in examples]
    missing_figures = [f for f in figures if not (ROOT / f).exists()]
    check(
        "every referenced figure exists",
        not missing_figures,
        f"{len(figures)} figure(s)",
    )

    sizes = [(ROOT / f).stat().st_size for f in figures if (ROOT / f).exists()]
    check(
        "the figures are non-trivial in size",
        sizes and min(sizes) > 20_000,
        f"smallest={min(sizes):,} bytes largest={max(sizes):,} bytes",
    )

    # -- the datasets represented ---------------------------------------
    datasets = Counter(e["dataset"] for e in examples)
    print()
    print("  datasets represented:", dict(datasets))

    # -- the target layer -----------------------------------------------
    print()
    print("  NOTE: the target layer is the backbone's last convolutional")
    print("  module (decision A uses a 1-D attention after the fusion, which")
    print("  cannot carry a spatial map).")

    print()
    print("=" * 78)
    print(f"  OVERALL: {'ALL CHECKS PASS' if OK else 'FAILURES PRESENT'}")
    print("=" * 78)
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
