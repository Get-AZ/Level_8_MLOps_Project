import csv
import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "training_data.csv"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "models"
    / "production_classifier"
    / "training_metadata.json"
)


def sha256_file(path: Path) -> str:
    """Calculate SHA-256 hash of a file."""

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_training_metadata():
    """Load production training metadata."""

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


def test_training_dataset_exists():
    """Production training dataset must exist."""

    assert DATASET_PATH.is_file()


def test_training_dataset_size_matches_metadata():
    """Dataset byte size must match production metadata."""

    metadata = load_training_metadata()

    expected_size = metadata["dataset_size"]
    actual_size = DATASET_PATH.stat().st_size

    assert actual_size == expected_size, (
        f"Dataset size mismatch: "
        f"expected {expected_size}, "
        f"got {actual_size}"
    )


def test_training_dataset_sha256_matches_metadata():
    """Dataset SHA-256 must match production metadata."""

    metadata = load_training_metadata()

    expected_sha256 = metadata["dataset_sha256"]
    actual_sha256 = sha256_file(DATASET_PATH)

    assert actual_sha256 == expected_sha256, (
        f"Dataset SHA-256 mismatch: "
        f"expected {expected_sha256}, "
        f"got {actual_sha256}"
    )


def test_training_dataset_is_readable():
    """Dataset must be readable as a CSV file."""

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8",
        newline=""
    ) as f:

        reader = csv.reader(f)

        header = next(reader)

    assert header
    assert len(header) > 0


def test_training_dataset_contains_target():
    """Training dataset must contain the expected target column."""

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8",
        newline=""
    ) as f:

        reader = csv.reader(f)

        header = next(reader)

    assert "y" in header


def test_training_dataset_is_not_empty():
    """Training dataset must contain at least one data row."""

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8",
        newline=""
    ) as f:

        reader = csv.reader(f)

        next(reader)

        first_data_row = next(reader, None)

    assert first_data_row is not None
