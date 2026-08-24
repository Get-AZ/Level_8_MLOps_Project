from pathlib import Path

import mlflow
from mlflow import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MLFLOW_DB = (
    PROJECT_ROOT
    / "mlflow_tracking"
    / "mlflow.db"
)

REGISTERED_MODEL = "Level_8_Production_Classifier"

EXPECTED_ALIAS = "production"
EXPECTED_VERSION = "1"
EXPECTED_RUN_ID = "8a8a0bdd22db4ed0a1afaf48187a03f8"


def get_mlflow_client():
    """Create a read-only MLflow client for the project registry."""

    assert MLFLOW_DB.is_file(), (
        f"MLflow database not found: {MLFLOW_DB}"
    )

    tracking_uri = f"sqlite:///{MLFLOW_DB}"

    mlflow.set_tracking_uri(tracking_uri)

    return MlflowClient(
        tracking_uri=tracking_uri
    )


def test_mlflow_registered_model_exists():
    """The production registered model must exist."""

    client = get_mlflow_client()

    model = client.get_registered_model(
        REGISTERED_MODEL
    )

    assert model.name == REGISTERED_MODEL


def test_mlflow_production_alias_exists():
    """The production alias must resolve successfully."""

    client = get_mlflow_client()

    model_version = client.get_model_version_by_alias(
        name=REGISTERED_MODEL,
        alias=EXPECTED_ALIAS
    )

    assert model_version is not None


def test_mlflow_production_alias_resolves_expected_version():
    """The production alias must resolve to the expected model version."""

    client = get_mlflow_client()

    model_version = client.get_model_version_by_alias(
        name=REGISTERED_MODEL,
        alias=EXPECTED_ALIAS
    )

    assert str(model_version.version) == EXPECTED_VERSION


def test_mlflow_production_alias_resolves_expected_run():
    """The production alias must resolve to the expected MLflow run."""

    client = get_mlflow_client()

    model_version = client.get_model_version_by_alias(
        name=REGISTERED_MODEL,
        alias=EXPECTED_ALIAS
    )

    assert model_version.run_id == EXPECTED_RUN_ID


def test_mlflow_production_alias_run_exists():
    """The MLflow run referenced by production must exist."""

    client = get_mlflow_client()

    model_version = client.get_model_version_by_alias(
        name=REGISTERED_MODEL,
        alias=EXPECTED_ALIAS
    )

    run = client.get_run(
        model_version.run_id
    )

    assert run.info.run_id == EXPECTED_RUN_ID


def test_mlflow_production_alias_run_finished():
    """The production MLflow run must have completed successfully."""

    client = get_mlflow_client()

    model_version = client.get_model_version_by_alias(
        name=REGISTERED_MODEL,
        alias=EXPECTED_ALIAS
    )

    run = client.get_run(
        model_version.run_id
    )

    assert run.info.status == "FINISHED"
