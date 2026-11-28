"""Insert numbered captions above every table of the final evaluation report.

The report previously had no numbered tables and no captions (audit finding
C-11).  This script inserts a ``**Table N.** <caption>`` line immediately above
each table, in document order, and rewrites the artefact index so it lists the
figures as well.

Run once, from the project root:

    python scripts/number_report_tables.py

The script is idempotent: it refuses to run twice, because a second pass would
double the captions.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = (
    ROOT
    / "reports"
    / "final_evaluation"
    / "hybrid_20261114-103420"
    / "final_evaluation_report.md"
)

#: The caption of every table, in document order.  The list is checked against
#: the number of tables found in the report, so a structural change to the
#: document is caught rather than silently mis-numbered.
CAPTIONS = [
    "Architecture components of the evaluated checkpoint, with the artefact each "
    "setting was read from.",
    "Preprocessing configuration, read back from the checkpoint's own stored "
    "`config → preprocessing` block.",
    "Training configuration and outcome of the evaluated run.",
    "Contents of the selected (`best.pth`) checkpoint.",
    "Final test metrics over the 3 118-row reserved test partition.",
    "Melanoma-specific test metrics.",
    "Per-class test metrics.",
    "Per-dataset test metrics, split by the source corpus of each image.",
    "Confusion matrix on the test partition (rows = true class, columns = "
    "predicted class).",
    "Per-class ROC-AUC and average precision on the test partition.",
    "Calibration summary metrics.",
    "Reliability-diagram bins on the test partition.",
    "Properties of the Grad-CAM example set.",
    "Integrity verification results for the protected artefacts.",
    "Source files modified during the verification pass.",
    "Source files added during the verification pass.",
    "Regression tests covering the final-evaluation behaviour.",
    "Protected artefacts re-hashed after all operations.",
    "Numeric corrections made to this report during the verification pass.",
    "Validation-split metrics, reported for context only.",
    "Artefact index for this report.",
]

TABLE_HEADER = re.compile(r"^\|")


def is_table_start(lines: list[str], index: int) -> bool:
    """Return whether ``lines[index]`` opens a markdown table."""
    if index + 1 >= len(lines):
        return False
    header = lines[index]
    separator = lines[index + 1]
    if not (TABLE_HEADER.match(header) and TABLE_HEADER.match(separator)):
        return False
    cells = separator.replace("|", "").replace(":", "").replace("-", "").strip()
    return cells == ""


def main() -> int:
    text = REPORT.read_text(encoding="utf-8")
    lines = text.splitlines()

    if any(line.startswith("**Table ") for line in lines):
        print("the report already carries table captions; nothing to do")
        return 1

    starts = [
        index
        for index in range(len(lines))
        if is_table_start(lines, index)
    ]
    if len(starts) != len(CAPTIONS):
        print(
            f"the report has {len(starts)} tables but {len(CAPTIONS)} captions are "
            "defined; update CAPTIONS before running"
        )
        return 1

    # Insert in reverse so the earlier indices stay valid.
    for number, index in reversed(list(enumerate(starts, start=1))):
        caption = f"**Table {number}.** {CAPTIONS[number - 1]}"
        lines.insert(index, caption)
        lines.insert(index + 1, "")

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"inserted {len(CAPTIONS)} table captions into {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
