"""Generate a unique-named dataset validation report.

Validates the ISIC 2018 one-hot loader, PAD-UFES-20 diagnostic/metadata
loader, and label mapping (SCC never folded into AKIEC) by exercising the
loaders on synthetic on-disk trees, then writes a JSON report to a
unique filename under reports/.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from data.label_mapping import (
    UNIFIED_CLASSES,
    UNIFIED_PLUS_SCC_CLASSES,
    build_label_mapping,
    normalise_label,
)
from data.loaders.ham10000 import HAM10000Loader
from data.loaders.isic2018 import ISIC2018Loader
from data.loaders.isic2019 import ISIC2019Loader
from data.loaders.pad_ufes20 import PADUFES20Loader

REPORT_DIR = Path("reports")


def _write_image(directory: Path, image_id: str, rng: np.random.Generator) -> Path:
    path = directory / f"{image_id}.jpg"
    arr = (rng.random((32, 32, 3)) * 255).astype(np.uint8)
    cv2.imwrite(str(path), arr)
    return path


def _make_ham10000(root: Path):
    image_dir = root / "HAM10000_images"
    image_dir.mkdir(parents=True)
    rows = []
    classes = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
    for index, code in enumerate(classes):
        image_id = f"ISIC_{index:05d}"
        _write_image(image_dir, image_id, np.random.default_rng(index))
        rows.append({"image_id": image_id, "dx": code, "lesion_id": f"lesion_{index}"})
    pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)
    return root


def _make_isic2018_long(root: Path):
    image_dir = root / "ISIC2018_Training_Input"
    image_dir.mkdir(parents=True)
    mask_dir = root / "ISIC2018_Training_GroundTruth"
    mask_dir.mkdir(parents=True)
    rows = []
    classes = ["MEL", "NV", "BCC", "AKIEC"]
    for index, code in enumerate(classes):
        image_id = f"ISIC_{index:05d}"
        _write_image(image_dir, image_id, np.random.default_rng(index))
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:24, 8:24] = 255
        cv2.imwrite(str(mask_dir / f"{image_id}.png"), mask)
        rows.append({"image": image_id, "diagnosis": code})
    pd.DataFrame(rows).to_csv(root / "ISIC2018_Training_GroundTruth.csv", index=False)
    return root


def _make_isic2018_one_hot(root: Path):
    image_dir = root / "ISIC2018_Training_Input"
    image_dir.mkdir(parents=True)
    classes = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
    rows = []
    for index, code in enumerate(classes):
        image_id = f"ISIC_{index:05d}"
        _write_image(image_dir, image_id, np.random.default_rng(index))
        row = {"image": image_id}
        for c in classes:
            row[c] = 1 if c == code else 0
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        root / "ISIC2018_Task3_Training_GroundTruth.csv", index=False
    )
    return root


def _make_pad_ufes20(root: Path, *, label_column: str, use_alias_fields: bool):
    image_dir = root / "images"
    image_dir.mkdir(parents=True)
    rows = []
    classes = ["MEL", "NV", "BCC", "AKIEC", "SCC"]
    for index, code in enumerate(classes):
        image_id = f"pad_{index:05d}"
        _write_image(image_dir, image_id, np.random.default_rng(index))
        row = {"image_id": image_id, label_column: code, "age": 40 + index}
        if use_alias_fields:
            row["gender"] = "Male"
            row["region"] = "face"
            row["history"] = "no"
        else:
            row["sex"] = "Male"
            row["localization"] = "face"
            row["skin_cancer_history"] = "no"
        rows.append(row)
    pd.DataFrame(rows).to_csv(root / "metadata_pad_ufes20.csv", index=False)
    return root


def _summary(loader) -> dict:
    manifest = loader.build_manifest()
    return {
        "loader": loader.name,
        "num_samples": len(manifest),
        "native_classes": manifest.class_list,
        "has_metadata": all(getattr(r, "has_metadata", False) for r in manifest.records),
        "metadata_fields": sorted(
            {k for r in manifest.records for k in (r.metadata or {})}
        ),
        "native_labels": sorted({r.native_label for r in manifest.records}),
        "scc_present": any(r.native_label == "SCC" for r in manifest.records),
        "scc_excluded_from_unified": any(
            r.native_label == "SCC" and r.class_index == -1 for r in manifest.records
        ),
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}

    # HAM10000 long format
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "ham10000"
        _make_ham10000(root)
        results["ham10000_long"] = _summary(HAM10000Loader(root=root))

    # ISIC 2018 long format
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "isic2018"
        _make_isic2018_long(root)
        results["isic2018_long"] = _summary(ISIC2018Loader(root=root))

    # ISIC 2018 one-hot format
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "isic2018_onehot"
        _make_isic2018_one_hot(root)
        results["isic2018_one_hot"] = _summary(ISIC2018Loader(root=root))

    # PAD-UFES-20 diagnostic column + canonical fields
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "pad_canonical"
        _make_pad_ufes20(root, label_column="diagnostic", use_alias_fields=False)
        results["pad_ufes20_diagnostic_canonical_fields"] = _summary(
            PADUFES20Loader(root=root)
        )

    # PAD-UFES-20 dx column + alias fields (gender/region/history)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "pad_alias"
        _make_pad_ufes20(root, label_column="dx", use_alias_fields=True)
        results["pad_ufes20_dx_alias_fields"] = _summary(PADUFES20Loader(root=root))

    # Label mapping: SCC excluded, never folded into AKIEC
    mapping = build_label_mapping(
        "isic2019",
        ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC"],
        target_classes=UNIFIED_CLASSES,
    )
    label_mapping_validation = {
        "scc_excluded": "SCC" in mapping.excluded_labels,
        "scc_to_unified_index": mapping.to_unified_index("SCC"),
        "scc_to_unified": mapping.to_unified("SCC") is None,
        "akiec_index_preserved": mapping.to_unified_index("AKIEC")
        == UNIFIED_CLASSES.index("AKIEC"),
        "unmapped_labels": mapping.unmapped_labels,
    }

    # PAD-UFES-20 aliases resolve correctly
    pad_mapping = build_label_mapping(
        "pad_ufes20",
        ["MEL", "NV", "BCC", "AKIEC", "BKL", "SCC"],
        target_classes=UNIFIED_CLASSES,
    )
    pad_alias_validation = {
        "ack_resolves_to_akiec": pad_mapping.to_unified("ack") == "AKIEC",
        "nev_resolves_to_nv": pad_mapping.to_unified("nev") == "NV",
        "sek_resolves_to_bkl": pad_mapping.to_unified("sek") == "BKL",
        "scc_excluded": "SCC" in pad_mapping.excluded_labels,
    }

    # Report filename: unique, never overwrite dataset_validation_report.json
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = REPORT_DIR / f"dataset_validation_report_{stamp}.json"

    report = {
        "generated_at": datetime.now().isoformat(),
        "validation": results,
        "label_mapping": label_mapping_validation,
        "pad_aliases": pad_alias_validation,
        "all_loaders_available": all(v["num_samples"] > 0 for v in results.values()),
        "scc_never_folded_into_akiec": label_mapping_validation["scc_excluded"],
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {report_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
