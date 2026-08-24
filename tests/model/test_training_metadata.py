import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    PROJECT_ROOT
    / "models"
    / "production_classifier"
    / "training_metadata.json"
)

EXPECTED_RUN_ID = "8a8a0bdd22db4ed0a1afaf48187a03f8"

REQUIRED_FIELDS = {
    "run_id",
    "dataset_sha256",
    "dataset_size",
    "validation_accuracy",
    "validation_precision",
    "validation_recall",
    "validation_f1",
    "validation_roc_auc",
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_roc_auc",
}

METRIC_FIELDS = {
    "validation_accuracy",
    "validation_precision",
    "validation_recall",
    "validation_f1",
    "validation_roc_auc",
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_roc_auc",
}


def load_metadata():
    """Load production training metadata."""

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


def test_training_metadata_exists():
    """Production training metadata must exist."""

    assert METADATA_PATH.is_file()


def test_training_metadata_is_valid_json():
    """Production training metadata must be valid JSON."""

    metadata = load_metadata()

    assert isinstance(metadata, dict)


def test_training_metadata_required_fields():
    """All required metadata fields must be present."""

    metadata = load_metadata()

    missing_fields = REQUIRED_FIELDS - set(metadata.keys())

    assert not missing_fields, (
        f"Missing metadata fields: "
        f"{sorted(missing_fields)}"
    )


def test_training_metadata_run_id():
    """Metadata must contain the expected MLflow run ID."""

    metadata = load_metadata()

    run_id = metadata["run_id"]

    assert isinstance(run_id, str)
    assert run_id
    assert run_id == EXPECTED_RUN_ID


def test_training_metadata_dataset_sha256():
    """Dataset SHA-256 must have the expected format."""

    metadata = load_metadata()

    dataset_sha256 = metadata["dataset_sha256"]

    assert isinstance(dataset_sha256, str)
    assert len(dataset_sha256) == hashlib.sha256().digest_size * 2

    assert all(
        character in "0123456789abcdef"
        for character in dataset_sha256
    )


def test_training_metadata_dataset_size():
    """Dataset size must be a positive integer."""

    metadata = load_metadata()

    dataset_size = metadata["dataset_size"]

    assert isinstance(dataset_size, int)
    assert dataset_size > 0


def test_training_metadata_metrics_are_numeric():
    """All validation and test metrics must be numeric."""

    metadata = load_metadata()

    for field in METRIC_FIELDS:

        value = metadata[field]

        assert isinstance(value, (int, float)), (
            f"{field} is not numeric: {value!r}"
        )


def test_training_metadata_metrics_are_valid():
    """All classification metrics must be within [0, 1]."""

    metadata = load_metadata()

    for field in METRIC_FIELDS:

        value = metadata[field]

        assert 0.0 <= value <= 1.0, (
            f"{field} is outside [0, 1]: {value}"
        )
