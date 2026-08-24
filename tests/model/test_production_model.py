import json
from pathlib import Path

import skops.io as sio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PRODUCTION_DIR = (
    PROJECT_ROOT
    / "models"
    / "production_classifier"
)

MODEL_PATH = (
    PRODUCTION_DIR
    / "model.skops"
)

METADATA_PATH = (
    PRODUCTION_DIR
    / "training_metadata.json"
)

EXPECTED_RUN_ID = "8a8a0bdd22db4ed0a1afaf48187a03f8"


def test_production_model_file_exists():
    """Production model artifact must exist."""
    assert MODEL_PATH.is_file()


def test_production_metadata_exists():
    """Production training metadata must exist."""
    assert METADATA_PATH.is_file()


def test_production_metadata_schema():
    """Production metadata must contain the required fields."""

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    required_fields = {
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

    missing_fields = required_fields - set(metadata.keys())

    assert not missing_fields, (
        f"Missing metadata fields: {sorted(missing_fields)}"
    )


def test_production_metadata_run_id():
    """Production metadata must belong to the expected MLflow run."""

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    assert metadata["run_id"] == EXPECTED_RUN_ID


def test_production_model_skops_readable():
    """The production skops artifact must be readable."""

    unknown_types = sio.get_untrusted_types(
        file=str(MODEL_PATH)
    )

    assert isinstance(unknown_types, list)


def test_production_model_loadable():
    """The production model must load successfully."""

    unknown_types = sio.get_untrusted_types(
        file=str(MODEL_PATH)
    )

    model = sio.load(
        str(MODEL_PATH),
        trusted=unknown_types
    )

    assert model is not None


def test_production_model_supports_predict():
    """The loaded production model must support prediction."""

    unknown_types = sio.get_untrusted_types(
        file=str(MODEL_PATH)
    )

    model = sio.load(
        str(MODEL_PATH),
        trusted=unknown_types
    )

    assert hasattr(model, "predict")
    assert callable(model.predict)
