from pathlib import Path
import hashlib
import json

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "training_data.csv"
PARAMS_FILE = PROJECT_ROOT / "params.yaml"
MODELS_DIR = PROJECT_ROOT / "models"

MLFLOW_DB = PROJECT_ROOT / "mlflow_tracking" / "mlflow.db"

EXPERIMENT_NAME = "Level_8_MLOps"


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_parameters():
    with open(PARAMS_FILE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {DATA_FILE}"
        )

    return pd.read_csv(DATA_FILE)


def build_pipeline(X):
    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    classifier = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def main():
    params = load_parameters()

    model_params = params.get("model", {})
    training_params = params.get("training", {})

    random_state = int(
        training_params.get(
            "random_state",
            model_params.get("random_state", 42),
        )
    )

    test_size = float(
        training_params.get("test_size", 0.20)
    )

    validation_size = float(
        training_params.get("validation_size", 0.20)
    )

    dataset = load_dataset()

    if "y" not in dataset.columns:
        raise ValueError(
            "Target column 'y' is required"
        )

    X = dataset.drop(columns=["y"])
    y = dataset["y"]

    label_mapping = {"no": 0, "yes": 1}

    unexpected_labels = set(y.dropna().unique()) - set(label_mapping.keys())

    if unexpected_labels:
        raise ValueError(
            f"Unexpected target labels detected: {sorted(unexpected_labels)}"
        )

    y = y.map(label_mapping)

    if y.isna().any():
        raise ValueError(
            "Target encoding produced missing values."
        )

    y = y.astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(
            f"Encoded target contains unexpected values: {sorted(y.unique())}"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    validation_fraction = validation_size / (1.0 - test_size)

    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=validation_fraction,
        random_state=random_state,
        stratify=y_train,
    )

    pipeline = build_pipeline(X_train)

    tracking_uri = f"sqlite:///{MLFLOW_DB}"

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise RuntimeError(
            f"MLflow experiment not found: {EXPERIMENT_NAME}"
        )

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:

        run_id = run.info.run_id

        mlflow.set_tag(
            "project",
            "Level_8_MLOps_Project",
        )

        mlflow.set_tag(
            "pipeline",
            "DVC train",
        )

        mlflow.set_tag(
            "dataset",
            "UCI Bank Marketing",
        )

        mlflow.log_param(
            "model.name",
            model_params.get(
                "name",
                "production_classifier",
            ),
        )

        mlflow.log_param(
            "model.random_state",
            model_params.get(
                "random_state",
                random_state,
            ),
        )

        mlflow.log_param(
            "training.test_size",
            test_size,
        )

        mlflow.log_param(
            "training.validation_size",
            validation_size,
        )

        mlflow.log_param(
            "training.random_state",
            random_state,
        )

        mlflow.log_param(
            "dataset.rows",
            int(len(dataset)),
        )

        mlflow.log_param(
            "dataset.columns",
            int(dataset.shape[1]),
        )

        dataset_sha256 = sha256_file(DATA_FILE)

        mlflow.log_param(
            "dataset.sha256",
            dataset_sha256,
        )

        mlflow.log_param(
            "dataset.size_bytes",
            int(DATA_FILE.stat().st_size),
        )

        pipeline.fit(X_train, y_train)

        validation_predictions = pipeline.predict(
            X_validation
        )

        validation_probabilities = pipeline.predict_proba(
            X_validation
        )[:, 1]

        validation_accuracy = accuracy_score(
            y_validation,
            validation_predictions,
        )

        validation_precision = precision_score(
            y_validation,
            validation_predictions,
            zero_division=0,
        )

        validation_recall = recall_score(
            y_validation,
            validation_predictions,
            zero_division=0,
        )

        validation_f1 = f1_score(
            y_validation,
            validation_predictions,
            zero_division=0,
        )

        validation_roc_auc = roc_auc_score(
            y_validation,
            validation_probabilities,
        )

        mlflow.log_metric(
            "validation_accuracy",
            validation_accuracy,
        )

        mlflow.log_metric(
            "validation_precision",
            validation_precision,
        )

        mlflow.log_metric(
            "validation_recall",
            validation_recall,
        )

        mlflow.log_metric(
            "validation_f1",
            validation_f1,
        )

        mlflow.log_metric(
            "validation_roc_auc",
            validation_roc_auc,
        )

        test_predictions = pipeline.predict(X_test)

        test_probabilities = pipeline.predict_proba(
            X_test
        )[:, 1]

        test_accuracy = accuracy_score(
            y_test,
            test_predictions,
        )

        test_precision = precision_score(
            y_test,
            test_predictions,
            zero_division=0,
        )

        test_recall = recall_score(
            y_test,
            test_predictions,
            zero_division=0,
        )

        test_f1 = f1_score(
            y_test,
            test_predictions,
            zero_division=0,
        )

        test_roc_auc = roc_auc_score(
            y_test,
            test_probabilities,
        )

        mlflow.log_metric(
            "test_accuracy",
            test_accuracy,
        )

        mlflow.log_metric(
            "test_precision",
            test_precision,
        )

        mlflow.log_metric(
            "test_recall",
            test_recall,
        )

        mlflow.log_metric(
            "test_f1",
            test_f1,
        )

        mlflow.log_metric(
            "test_roc_auc",
            test_roc_auc,
        )

        MODELS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        model_path = MODELS_DIR / "production_classifier"

        mlflow.sklearn.save_model(
            pipeline,
            str(model_path),
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.compose._column_transformer._RemainderColsList",
            ],
        )

        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format="skops",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.compose._column_transformer._RemainderColsList",
            ],
        )

        model_logging_metadata = {
            "mlflow_model_uri": getattr(
                model_info,
                "model_uri",
                None,
            ),
            "mlflow_model_id": getattr(
                model_info,
                "model_id",
                None,
            ),
            "mlflow_model_artifact_path": getattr(
                model_info,
                "artifact_path",
                None,
            ),
        }

        metadata = {
            "run_id": run_id,
            "dataset_sha256": dataset_sha256,
            "dataset_size": DATA_FILE.stat().st_size,
            "validation_accuracy": validation_accuracy,
            "validation_precision": validation_precision,
            "validation_recall": validation_recall,
            "validation_f1": validation_f1,
            "validation_roc_auc": validation_roc_auc,
            "test_accuracy": test_accuracy,
            "test_precision": test_precision,
            "test_recall": test_recall,
            "test_f1": test_f1,
            "test_roc_auc": test_roc_auc,
            "mlflow_model_uri": model_logging_metadata["mlflow_model_uri"],
            "mlflow_model_id": model_logging_metadata["mlflow_model_id"],
            "mlflow_model_artifact_path": model_logging_metadata["mlflow_model_artifact_path"],
        }

        metadata_file = MODELS_DIR / "training_metadata.json"

        with open(
            metadata_file,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                metadata,
                f,
                indent=2,
            )

        mlflow.log_artifact(
            str(metadata_file),
            artifact_path="metadata",
        )

        print("MLflow run completed")
        print(f"RUN ID → {run_id}")
        print(f"MODEL → {model_path}")
        print(f"TEST ROC-AUC → {test_roc_auc:.6f}")


if __name__ == "__main__":
    main()
