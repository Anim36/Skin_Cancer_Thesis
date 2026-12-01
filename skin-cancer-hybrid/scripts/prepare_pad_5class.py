"""Prepare the PAD-UFES-20 dataset for the 5-class experiment."""
from pathlib import Path
from data.pipeline import prepare_data_from_pad_audited_split
from utils.config import load_config

def main():
    # Load default configuration
    config = load_config()

    # Define the 5-class taxonomy (SCC excluded)
    pad_5class_taxonomy = ["MEL", "NV", "BCC", "AKIEC", "BKL"]

    # Locate the audited split artifact for PAD-UFES-20
    manifest_path = Path(config.get("data.pad_audited_manifest_path", "reports/dataset_inspection/pad_audit/pad_7class_split.csv"))
    if not manifest_path.is_absolute():
        manifest_path = Path(config.get("project.root", ".")) / manifest_path

    # Run the dedicated audited split pipeline for PAD-UFES-20
    prepared = prepare_data_from_pad_audited_split(
        config,
        manifest_path=manifest_path,
        expected_classes=pad_5class_taxonomy,
    )

    print(prepared.summary())

if __name__ == "__main__":
    main()
