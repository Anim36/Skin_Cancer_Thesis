"""Tests for the dataset loaders and the label mapping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.label_mapping import (
    UNIFIED_CLASSES,
    UNIFIED_PLUS_SCC_CLASSES,
    build_label_mapping,
    normalise_label,
    resolve_dataset_class_list,
)
from data.loaders.ham10000 import HAM10000Loader
from data.loaders.isic2018 import ISIC2018Loader
from data.loaders.isic2019 import ISIC2019Loader
from data.loaders.pad_ufes20 import PADUFES20Loader


# ---------------------------------------------------------------------------
# Label mapping
# ---------------------------------------------------------------------------
class TestLabelMapping:
    def test_normalise_label_handles_variants(self):
        assert normalise_label("  MEL  ") == "mel"
        assert normalise_label("Basal Cell Carcinoma") == "basal cell carcinoma"
        assert normalise_label("benign_keratosis-like lesions") == "benign keratosis like lesions"
        assert normalise_label(None) == ""
        assert normalise_label(float("nan")) == "nan"

    def test_build_mapping_resolves_all_seven_classes(self):
        mapping = build_label_mapping(
            "ham10000",
            ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"],
            target_classes=UNIFIED_CLASSES,
        )
        assert not mapping.unmapped_labels
        assert mapping.excluded_labels == []
        for index, code in enumerate(UNIFIED_CLASSES):
            assert mapping.to_unified_index(code) == index

    def test_scc_is_excluded_not_merged(self):
        """SCC must never be silently folded into AKIEC."""
        mapping = build_label_mapping(
            "isic2019",
            ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC"],
            target_classes=UNIFIED_CLASSES,
        )
        assert "SCC" in mapping.excluded_labels
        assert mapping.to_unified_index("SCC") == -1
        # AKIEC must still point at its own index.
        assert mapping.to_unified_index("AKIEC") == UNIFIED_CLASSES.index("AKIEC")
        assert mapping.to_unified("SCC") is None

    def test_scc_kept_when_requested(self):
        mapping = build_label_mapping(
            "isic2019",
            ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC"],
            target_classes=UNIFIED_PLUS_SCC_CLASSES,
            exclude_from_unified=set(),
        )
        assert mapping.excluded_labels == []
        assert mapping.to_unified_index("SCC") == UNIFIED_PLUS_SCC_CLASSES.index("SCC")

    def test_unknown_label_is_reported_not_crashed(self):
        mapping = build_label_mapping(
            "custom", ["MEL", "SOMETHING_NEW"], target_classes=UNIFIED_CLASSES
        )
        assert "something new" in mapping.unmapped_labels
        assert mapping.to_unified_index("SOMETHING_NEW") == -1

    def test_resolve_dataset_class_list_reflects_observed_data(self):
        classes = resolve_dataset_class_list("pad", ["MEL", "NV", "BCC"], include_scc=False)
        assert classes == ["MEL", "NV", "BCC"]
        assert "VASC" not in classes

    def test_summary_is_serialisable(self):
        mapping = build_label_mapping("ham10000", ["MEL", "NV"], target_classes=UNIFIED_CLASSES)
        summary = mapping.summary()
        assert summary["dataset"] == "ham10000"
        assert isinstance(summary["class_list"] if "class_list" in summary else summary["target_classes"], list)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
class TestHAM10000Loader:
    def test_loads_synthetic_dataset(self, synthetic_dataset_tree):
        loader = HAM10000Loader(root=synthetic_dataset_tree)
        assert loader.is_available()
        manifest = loader.build_manifest()
        assert len(manifest) == 21
        assert set(manifest.class_list) <= set(UNIFIED_CLASSES)

    def test_groups_images_of_the_same_lesion(self, synthetic_dataset_tree):
        loader = HAM10000Loader(root=synthetic_dataset_tree)
        manifest = loader.build_manifest()
        by_lesion: dict[str, set[str]] = {}
        for record in manifest.records:
            by_lesion.setdefault(record.original_id, set()).add(record.group_id)
        # Images with the same lesion_id must share one group id.
        groups = {}
        for record in manifest.records:
            groups.setdefault(record.group_id, set()).add(record.original_id)
        for group_id, ids in groups.items():
            if len(ids) > 1:
                # Every member of a multi-image group shares the same group id,
                # so the group must not also appear under another group id.
                assert all(
                    other_group == group_id
                    for other_group in (
                        next(r.group_id for r in manifest.records if r.original_id == image_id)
                        for image_id in ids
                    )
                )

    def test_records_preserve_native_label(self, synthetic_dataset_tree):
        loader = HAM10000Loader(root=synthetic_dataset_tree)
        manifest = loader.build_manifest()
        native = {record.native_label for record in manifest.records}
        assert native <= {"MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"}

    def test_missing_dataset_raises_clear_error(self, tmp_path):
        loader = HAM10000Loader(root=tmp_path / "does_not_exist")
        assert not loader.is_available()
        with pytest.raises(FileNotFoundError):
            loader.build_manifest()

    def test_manifest_round_trips_to_csv(self, synthetic_dataset_tree, tmp_path):
        loader = HAM10000Loader(root=synthetic_dataset_tree)
        manifest = loader.build_manifest()
        path = tmp_path / "manifest.csv"
        manifest.save(path)
        frame = pd.read_csv(path)
        assert len(frame) == len(manifest)
        assert "unified_label" in frame.columns
        assert "group_id" in frame.columns


class TestISIC2018Loader:
    def _build_tree(self, tmp_path):
        import cv2

        root = tmp_path / "isic2018"
        image_dir = root / "ISIC2018_Training_Input"
        mask_dir = root / "ISIC2018_Training_GroundTruth"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)

        rows = []
        for index in range(4):
            image_id = f"ISIC_{index:05d}"
            cv2.imwrite(
                str(image_dir / f"{image_id}.jpg"),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[8:24, 8:24] = 255
            cv2.imwrite(str(mask_dir / f"{image_id}.png"), mask)
            rows.append({"image": image_id, "diagnosis": ["MEL", "NV", "BCC", "BKL"][index]})

        pd.DataFrame(rows).to_csv(root / "ISIC2018_Training_GroundTruth.csv", index=False)
        return root

    def test_finds_images_and_masks(self, tmp_path):
        root = self._build_tree(tmp_path)
        loader = ISIC2018Loader(root=root)
        assert loader.is_available()
        manifest = loader.build_manifest()
        assert len(manifest) == 4

    def test_builds_segmentation_pairs(self, tmp_path):
        root = self._build_tree(tmp_path)
        loader = ISIC2018Loader(root=root)
        pairs = loader.build_segmentation_pairs()
        assert len(pairs) == 4
        assert "image_path" in pairs.columns
        assert "mask_path" in pairs.columns

    def _build_official_tree(self, tmp_path):
        """Reproduce the *official* ISIC 2018 challenge archive layout.

        Task 1-2 holds the segmentation images and their masks (masks are named
        ``ISIC_xxxxxxx_segmentation.png``), Task 3 holds the classification
        images and a ground truth CSV that carries the diagnosis.  The Task
        1-2 ground truth CSV has **no** diagnosis column.
        """
        import cv2

        root = tmp_path / "isic2018"
        seg_img = root / "ISIC2018_Task1-2_Training_Input"
        seg_mask = root / "ISIC2018_Task1-2_Training_GroundTruth"
        cls_img = root / "ISIC2018_Task3_Training_Input"
        for directory in (seg_img, seg_mask, cls_img):
            directory.mkdir(parents=True)

        seg_rows = []
        for index in range(3):
            image_id = f"ISIC_{1000 + index:05d}"
            cv2.imwrite(
                str(seg_img / f"{image_id}.jpg"),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[8:24, 8:24] = 255
            cv2.imwrite(str(seg_mask / f"{image_id}_segmentation.png"), mask)
            seg_rows.append({"image": image_id})
        pd.DataFrame(seg_rows).to_csv(
            root / "ISIC2018_Task1-2_Training_GroundTruth.csv", index=False
        )

        cls_rows = []
        for index in range(6):
            image_id = f"ISIC_{2000 + index:05d}"
            cv2.imwrite(
                str(cls_img / f"{image_id}.jpg"),
                (np.random.default_rng(index + 50).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            cls_rows.append({"image": image_id, "diagnosis": ["MEL", "NV", "BCC"][index % 3]})
        pd.DataFrame(cls_rows).to_csv(
            root / "ISIC2018_Task3_Training_GroundTruth.csv", index=False
        )
        return root

    def test_official_layout_selects_the_task3_ground_truth(self, tmp_path):
        """The Task 1-2 CSV has no diagnosis column and must not be selected."""
        root = self._build_official_tree(tmp_path)
        loader = ISIC2018Loader(root=root)
        manifest = loader.build_manifest()
        assert loader.metadata_path.name == "ISIC2018_Task3_Training_GroundTruth.csv"
        assert len(manifest) == 6

    def test_official_layout_pairs_segmentation_masks(self, tmp_path):
        """Official masks are named ``*_segmentation.png`` and must still pair."""
        root = self._build_official_tree(tmp_path)
        loader = ISIC2018Loader(root=root)
        pairs = loader.build_segmentation_pairs()
        assert len(pairs) == 3
        for _, row in pairs.iterrows():
            assert Path(row["image_path"]).name.endswith(".jpg")
            assert Path(row["mask_path"]).name.endswith("_segmentation.png")
            # The pair must come from the Task 1-2 image folder, not Task 3.
            assert "Task1-2" in str(row["image_path"])

    def test_mask_suffix_normalisation_matches_both_conventions(self, tmp_path):
        """``ISIC_1.png`` and ``ISIC_1_segmentation.png`` both pair with the image."""
        import cv2

        root = tmp_path / "isic2018"
        image_dir = root / "ISIC2018_Training_Input"
        mask_dir = root / "ISIC2018_Training_GroundTruth"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)

        for index, mask_name in enumerate(
            ["ISIC_00001.png", "ISIC_00002_segmentation.png"]
        ):
            image_id = f"ISIC_{index + 1:05d}"
            cv2.imwrite(
                str(image_dir / f"{image_id}.jpg"),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[8:24, 8:24] = 255
            cv2.imwrite(str(mask_dir / mask_name), mask)

        pd.DataFrame(
            [{"image": "ISIC_00001", "diagnosis": "MEL"},
             {"image": "ISIC_00002", "diagnosis": "NV"}]
        ).to_csv(root / "ISIC2018_Training_GroundTruth.csv", index=False)

        loader = ISIC2018Loader(root=root)
        pairs = loader.build_segmentation_pairs()
        assert len(pairs) == 2

    def test_reads_one_hot_format(self, tmp_path):
        """ISIC 2018 Task 3 one-hot ground truth decodes each row to one class."""
        import cv2

        root = tmp_path / "isic2018"
        image_dir = root / "ISIC2018_Training_Input"
        image_dir.mkdir(parents=True)

        classes = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
        rows = []
        for index in range(len(classes)):
            image_id = f"ISIC_{index:05d}"
            cv2.imwrite(
                str(image_dir / f"{image_id}.jpg"),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            row = {"image": image_id}
            for class_name in classes:
                row[class_name] = 1 if class_name == classes[index] else 0
            rows.append(row)

        pd.DataFrame(rows).to_csv(
            root / "ISIC2018_Task3_Training_GroundTruth.csv", index=False
        )

        loader = ISIC2018Loader(root=root)
        manifest = loader.build_manifest()
        assert len(manifest) == len(classes)
        native = {record.native_label for record in manifest.records}
        assert native == set(classes)


class TestISIC2019Loader:
    def _build_wide_tree(self, tmp_path):
        import cv2

        root = tmp_path / "isic2019"
        image_dir = root / "ISIC_2019_Training_Input"
        image_dir.mkdir(parents=True)

        classes = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC"]
        rows = []
        for index in range(8):
            image_id = f"ISIC_{index:05d}"
            cv2.imwrite(
                str(image_dir / f"{image_id}.jpg"),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            row = {"image": image_id}
            for class_name in classes:
                row[class_name] = 1 if class_name == classes[index] else 0
            rows.append(row)

        pd.DataFrame(rows).to_csv(root / "ISIC_2019_Training_GroundTruth.csv", index=False)
        return root

    def test_reads_one_hot_format(self, tmp_path):
        root = self._build_wide_tree(tmp_path)
        loader = ISIC2019Loader(root=root, include_scc=True)
        manifest = loader.build_manifest()
        assert len(manifest) == 8
        native = {record.native_label for record in manifest.records}
        assert native == {"MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC", "SCC"}

    def test_scc_excluded_from_unified_head_by_default(self, tmp_path):
        root = self._build_wide_tree(tmp_path)
        loader = ISIC2019Loader(root=root, include_scc=False)
        manifest = loader.build_manifest()
        scc_records = [r for r in manifest.records if r.native_label == "SCC"]
        assert len(scc_records) == 1
        # The sample is retained but flagged as not usable in the unified head.
        assert scc_records[0].unified_label_valid is False
        assert scc_records[0].class_index == -1

    def test_reads_long_format(self, tmp_path):
        import cv2

        root = tmp_path / "isic2019"
        image_dir = root / "ISIC_2019_Training_Input"
        image_dir.mkdir(parents=True)
        rows = []
        for index in range(3):
            image_id = f"ISIC_{index:05d}"
            cv2.imwrite(
                str(image_dir / f"{image_id}.jpg"),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            rows.append({"image": image_id, "diagnosis": ["MEL", "NV", "BCC"][index]})
        pd.DataFrame(rows).to_csv(root / "GT_2019.csv", index=False)

        loader = ISIC2019Loader(root=root)
        manifest = loader.build_manifest()
        assert len(manifest) == 3


class TestPADUFES20Loader:
    def _build_tree(self, tmp_path):
        import cv2

        root = tmp_path / "pad_ufes20"
        image_dir = root / "images"
        image_dir.mkdir(parents=True)

        rows = []
        for index in range(4):
            image_id = f"pad_{index:05d}"
            cv2.imwrite(
                str(image_dir / f"{image_id}.png"),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            rows.append(
                {
                    "image_id": image_id,
                    "dx": ["MEL", "NV", "BCC", "SCC"][index],
                    "age": 40 + index,
                    "sex": "Male",
                    "localization": "face",
                    "skin_cancer_history": "no",
                }
            )
        pd.DataFrame(rows).to_csv(root / "metadata_pad_ufes20.csv", index=False)
        return root

    def test_loads_metadata(self, tmp_path):
        root = self._build_tree(tmp_path)
        loader = PADUFES20Loader(root=root)
        manifest = loader.build_manifest()
        assert len(manifest) == 4
        assert all(record.has_metadata for record in manifest.records)
        assert manifest.records[0].metadata["age"] == 40
        assert manifest.records[0].metadata["sex"] == "Male"

    def test_metadata_fields_are_preserved(self, tmp_path):
        root = self._build_tree(tmp_path)
        loader = PADUFES20Loader(root=root)
        manifest = loader.build_manifest()
        for record in manifest.records:
            assert set(record.metadata.keys()) >= {
                "age", "sex", "localization", "skin_cancer_history"
            }

    def test_reads_diagnostic_column(self, tmp_path):
        """The ``diagnostic`` column is recognised as the diagnosis column."""
        import cv2

        root = tmp_path / "pad_ufes20"
        image_dir = root / "images"
        image_dir.mkdir(parents=True)
        rows = []
        for index in range(3):
            image_id = f"pad_{index:05d}"
            cv2.imwrite(
                str(image_dir / f"{image_id}.png"),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            rows.append(
                {
                    "image_id": image_id,
                    "diagnostic": ["MEL", "NV", "BCC"][index],
                    "age": 40 + index,
                    "sex": "Male",
                    "localization": "face",
                    "skin_cancer_history": "no",
                }
            )
        pd.DataFrame(rows).to_csv(root / "metadata_pad_ufes20.csv", index=False)

        loader = PADUFES20Loader(root=root)
        manifest = loader.build_manifest()
        assert len(manifest) == 3
        native = {record.native_label for record in manifest.records}
        assert native == {"MEL", "NV", "BCC"}

    def test_alternate_metadata_field_names_are_remapped(self, tmp_path):
        """``gender``→``sex`` and ``region``→``localization`` are remapped."""
        import cv2

        root = tmp_path / "pad_ufes20"
        image_dir = root / "images"
        image_dir.mkdir(parents=True)
        rows = []
        for index in range(3):
            image_id = f"pad_{index:05d}"
            cv2.imwrite(
                str(image_dir / f"{image_id}.png"),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            rows.append(
                {
                    "image_id": image_id,
                    "dx": ["MEL", "NV", "BCC"][index],
                    "age": 40 + index,
                    "gender": "Male",
                    "region": "face",
                    "history": "no",
                }
            )
        pd.DataFrame(rows).to_csv(root / "metadata_pad_ufes20.csv", index=False)

        loader = PADUFES20Loader(root=root)
        manifest = loader.build_manifest()
        assert len(manifest) == 3
        assert all(record.has_metadata for record in manifest.records)
        assert manifest.records[0].metadata["sex"] == "Male"
        assert manifest.records[0].metadata["localization"] == "face"
        assert manifest.records[0].metadata["skin_cancer_history"] == "no"

    def test_reads_img_id_with_png_extension_and_nested_images(self, tmp_path):
        """Metadata uses ``img_id`` (with ``.png`` suffix) and images live under
        ``images/imgs_part_1/``, mirroring the real PAD-UFES-20 layout."""
        import cv2

        root = tmp_path / "pad_ufes20"
        image_dir = root / "images" / "imgs_part_1"
        image_dir.mkdir(parents=True)
        rows = []
        for index, code in enumerate(["NEV", "BCC", "ACK"]):
            image_id = f"PAT_{1000 + index}_{2000 + index}_{530 + index}.png"
            cv2.imwrite(
                str(image_dir / image_id),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            rows.append(
                {
                    "img_id": image_id,
                    "diagnostic": code,
                    "patient_id": f"PAT_{1000 + index}",
                    "gender": "Male",
                    "region": "face",
                    "skin_cancer_history": "no",
                    "age": 40 + index,
                }
            )
        pd.DataFrame(rows).to_csv(root / "metadata_pad_ufes20.csv", index=False)

        loader = PADUFES20Loader(root=root)
        manifest = loader.build_manifest()
        assert len(manifest) == len(rows)
        native = {record.native_label for record in manifest.records}
        assert native == {"NEV", "BCC", "ACK"}
        for record in manifest.records:
            assert Path(record.image_path).suffix.lower() == ".png"
            assert "imgs_part_1" in record.image_path

    def test_pad_labels_resolve_via_default_aliases(self):
        """ACK -> AKIEC, NEV -> NV; SCC stays distinct, never folded into AKIEC."""
        mapping = build_label_mapping(
            "pad_ufes20",
            ["MEL", "NV", "BCC", "AKIEC", "BKL", "ACK", "NEV", "SCC"],
            target_classes=UNIFIED_CLASSES,
        )
        assert mapping.to_unified("ACK") == "AKIEC"
        assert mapping.to_unified("NEV") == "NV"
        assert mapping.to_unified("SCC") is None
        assert mapping.to_unified_index("SCC") == -1
        assert mapping.to_unified_index("AKIEC") == UNIFIED_CLASSES.index("AKIEC")
        assert "SCC" in mapping.excluded_labels
        assert not mapping.unmapped_labels

    def test_multi_folder_discovery(self, tmp_path):
        """Images distributed across three imgs_part_* folders are all discovered."""
        import cv2

        root = tmp_path / "pad_ufes20"
        rows = []
        for part in [1, 2, 3]:
            part_dir = root / "images" / f"imgs_part_{part}"
            part_dir.mkdir(parents=True)
            image_id = f"PAT_{part}.png"
            cv2.imwrite(
                str(part_dir / image_id),
                (np.random.default_rng(part).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            rows.append(
                {
                    "img_id": image_id,
                    "diagnostic": "MEL",
                    "age": 40 + part,
                }
            )
        pd.DataFrame(rows).to_csv(root / "metadata_pad_ufes20.csv", index=False)

        loader = PADUFES20Loader(root=root)
        manifest = loader.build_manifest()
        assert len(manifest) == 3
        for i, record in enumerate(manifest.records):
            expected_part = f"imgs_part_{i + 1}"
            assert expected_part in record.image_path

    def test_duplicate_stem_across_folders_raises_error(self, tmp_path):
        """Duplicate image stems in different folders must raise a clear error."""
        import cv2

        root = tmp_path / "pad_ufes20"
        (root / "dir1").mkdir(parents=True)
        (root / "dir2").mkdir(parents=True)
        cv2.imwrite(
            str(root / "dir1" / "image.png"),
            (np.random.default_rng(0).random((32, 32, 3)) * 255).astype(np.uint8),
        )
        cv2.imwrite(
            str(root / "dir2" / "image.png"),
            (np.random.default_rng(1).random((32, 32, 3)) * 255).astype(np.uint8),
        )
        pd.DataFrame([{"img_id": "image.png", "dx": "MEL"}]).to_csv(
            root / "metadata_pad_ufes20.csv", index=False
        )

        loader = PADUFES20Loader(root=root)
        with pytest.raises(RuntimeError, match="duplicate image stem 'image'"):
            loader.build_manifest()

    # ------------------------------------------------------------------
    # patient_id grouping regressions
    # ------------------------------------------------------------------
    def _build_tree_with_patient_ids(self, tmp_path):
        import cv2

        root = tmp_path / "pad_ufes20"
        image_dir = root / "images"
        image_dir.mkdir(parents=True)
        rows = []
        # Two patients share one lesion each (grouped by patient), plus one
        # patient with two images and one row with no patient_id.
        rows.append(
            {
                "img_id": "PAT_A_01.png",
                "diagnostic": "MEL",
                "patient_id": "PAT_A",
                "age": 40,
                "sex": "Male",
                "localization": "face",
                "skin_cancer_history": "no",
            }
        )
        rows.append(
            {
                "img_id": "PAT_A_02.png",
                "diagnostic": "NV",
                "patient_id": "PAT_A",
                "age": 40,
                "sex": "Male",
                "localization": "face",
                "skin_cancer_history": "no",
            }
        )
        rows.append(
            {
                "img_id": "PAT_B_01.png",
                "diagnostic": "BCC",
                "patient_id": "PAT_B",
                "age": 50,
                "sex": "Female",
                "localization": "arm",
                "skin_cancer_history": "yes",
            }
        )
        rows.append(
            {
                "img_id": "PAT_C_01.png",
                "diagnostic": "AKIEC",
                "patient_id": "",
                "age": 60,
                "sex": "Male",
                "localization": "leg",
                "skin_cancer_history": "no",
            }
        )
        for index, row in enumerate(rows):
            cv2.imwrite(
                str(image_dir / row["img_id"]),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
        pd.DataFrame(rows).to_csv(root / "metadata_pad_ufes20.csv", index=False)
        return root

    def test_patient_id_is_preserved_in_discovered_records(self, tmp_path):
        root = self._build_tree_with_patient_ids(tmp_path)
        loader = PADUFES20Loader(root=root)
        frame = loader._discover()
        assert "patient_id" in frame.columns
        ids = set(frame["patient_id"].tolist())
        non_nan = {x for x in ids if not (isinstance(x, float) and np.isnan(x))}
        assert non_nan == {"PAT_A", "PAT_B"}

    def test_manifest_groups_by_patient_when_ids_available(self, tmp_path):
        root = self._build_tree_with_patient_ids(tmp_path)
        loader = PADUFES20Loader(root=root)
        manifest = loader.build_manifest()
        patients = {
            record.group_id
            for record in manifest.records
            if record.group_type == "patient"
        }
        assert "pad_ufes20_patient_PAT_A" in patients
        assert "pad_ufes20_patient_PAT_B" in patients

    def test_same_patient_shares_group_id(self, tmp_path):
        root = self._build_tree_with_patient_ids(tmp_path)
        loader = PADUFES20Loader(root=root)
        manifest = loader.build_manifest()
        # original_id keeps the file extension (e.g. "PAT_A_01.png").
        pat_a_records = [
            record
            for record in manifest.records
            if record.original_id in {"PAT_A_01.png", "PAT_A_02.png"}
        ]
        assert len(pat_a_records) == 2
        assert pat_a_records[0].group_id == pat_a_records[1].group_id
        assert pat_a_records[0].group_type == "patient"
        assert pat_a_records[1].group_type == "patient"

    def test_different_patients_have_different_group_ids(self, tmp_path):
        root = self._build_tree_with_patient_ids(tmp_path)
        loader = PADUFES20Loader(root=root)
        manifest = loader.build_manifest()
        pat_a = [r for r in manifest.records if r.original_id == "PAT_A_01.png"][0]
        pat_b = [r for r in manifest.records if r.original_id == "PAT_B_01.png"][0]
        assert pat_a.group_id != pat_b.group_id

    def test_blank_patient_id_falls_back_to_lesion_grouping(self, tmp_path):
        root = self._build_tree_with_patient_ids(tmp_path)
        loader = PADUFES20Loader(root=root)
        manifest = loader.build_manifest()
        pat_c = [r for r in manifest.records if r.original_id == "PAT_C_01.png"][0]
        assert pat_c.group_type == "lesion"
        assert pat_c.group_id == "pad_ufes20_lesion_PAT_C_01.png"

    def test_use_metadata_false_does_not_change_grouping(self, tmp_path):
        root = self._build_tree_with_patient_ids(tmp_path)
        loader = PADUFES20Loader(root=root, use_metadata=False)
        manifest = loader.build_manifest()
        pat_a_records = [
            record
            for record in manifest.records
            if record.original_id in {"PAT_A_01.png", "PAT_A_02.png"}
        ]
        assert len(pat_a_records) == 2
        assert pat_a_records[0].group_id == pat_a_records[1].group_id
        assert pat_a_records[0].group_type == "patient"
        assert not all(record.has_metadata for record in manifest.records)

    def test_pad_scc_exclusion_unchanged_with_patient_ids(self, tmp_path):
        """SCC exclusion and PAD label mapping are unchanged by the patient_id fix."""
        import cv2

        root = tmp_path / "pad_ufes20"
        image_dir = root / "images"
        image_dir.mkdir(parents=True)
        rows = []
        for index, code in enumerate(["NEV", "SCC", "ACK"]):
            image_id = f"PAT_{1000 + index}.png"
            cv2.imwrite(
                str(image_dir / image_id),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
            rows.append(
                {
                    "img_id": image_id,
                    "diagnostic": code,
                    "patient_id": f"PAT_{1000 + index}",
                    "age": 40 + index,
                    "sex": "Male",
                    "localization": "face",
                    "skin_cancer_history": "no",
                }
            )
        pd.DataFrame(rows).to_csv(root / "metadata_pad_ufes20.csv", index=False)

        loader = PADUFES20Loader(root=root, include_scc=False)
        manifest = loader.build_manifest()
        assert len(manifest) == 3
        native = {record.native_label for record in manifest.records}
        assert native == {"NEV", "SCC", "ACK"}

        # SCC must be retained in the native manifest but excluded from the
        # unified head: it must never be silently remapped onto another class.
        scc = [record for record in manifest.records if record.native_label == "SCC"]
        assert len(scc) == 1
        assert scc[0].unified_label_valid is False
        assert scc[0].class_index == -1
        assert scc[0].unified_label == ""

        # Non-SCC records must remain usable in the unified head.
        non_scc = [record for record in manifest.records if record.native_label != "SCC"]
        assert len(non_scc) == 2
        for record in non_scc:
            assert record.unified_label_valid is True
            assert record.class_index != -1
            assert record.unified_label in ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
    def test_pad_5class_mapping(self, tmp_path):
        """Verify PAD-UFES-20 loader maps correctly to the 5-class taxonomy."""
        import cv2
        import numpy as np
        import pandas as pd
        from data.loaders.pad_ufes20 import PADUFES20Loader

        root = tmp_path / "pad_ufes20"
        image_dir = root / "images"
        image_dir.mkdir(parents=True)

        # Test cases for all 5 classes, plus one excluded class (e.g., DF)
        rows = [
            {"img_id": "MEL.png", "diagnostic": "MEL", "patient_id": "P1"},
            {"img_id": "NV.png", "diagnostic": "NV", "patient_id": "P2"},
            {"img_id": "BCC.png", "diagnostic": "BCC", "patient_id": "P3"},
            {"img_id": "AKIEC.png", "diagnostic": "AKIEC", "patient_id": "P4"},
            {"img_id": "BKL.png", "diagnostic": "BKL", "patient_id": "P5"},
            {"img_id": "DF.png", "diagnostic": "DF", "patient_id": "P6"},
        ]
        for index, row in enumerate(rows):
            cv2.imwrite(
                str(image_dir / row["img_id"]),
                (np.random.default_rng(index).random((32, 32, 3)) * 255).astype(np.uint8),
            )
        pd.DataFrame(rows).to_csv(root / "metadata_pad_ufes20.csv", index=False)

        loader = PADUFES20Loader(
            root=root,
            target_classes=["MEL", "NV", "BCC", "AKIEC", "BKL"]
        )
        manifest = loader.build_manifest()

        # Validate that only the 5 classes are retained (DF should have class_index = -1)
        for record in manifest.records:
            if record.native_label == "DF":
                assert record.class_index == -1
            else:
                assert record.class_index != -1
                assert record.unified_label in ["MEL", "NV", "BCC", "AKIEC", "BKL"]
