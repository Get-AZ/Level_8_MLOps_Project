import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from app.config import (
    Config,
    DevelopmentConfig,
    ProductionConfig,
    get_config_class,
)


def test_application_factory():
    app = create_app()

    assert app is not None


def test_health_endpoint():
    app = create_app()
    client = app.test_client()

    response = client.get("/health")

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "ok"
    assert data["service"] == "Level 8 MLOps Flask API"
    assert data["model_available"] is False
    assert data["prediction_ready"] is False


def test_predict_endpoint_deferred():
    app = create_app()
    client = app.test_client()

    response = client.post("/predict")

    assert response.status_code == 503

    data = response.get_json()

    assert data["status"] == "deferred"
    assert (
        data["message"]
        == "Prediction is unavailable until a trained model artifact exists."
    )


def test_required_routes_registered():
    app = create_app()

    routes = {
        rule.rule
        for rule in app.url_map.iter_rules()
    }

    assert "/health" in routes
    assert "/predict" in routes


def test_health_method_contract():
    app = create_app()
    client = app.test_client()

    response = client.post("/health")

    assert response.status_code == 405


def test_predict_method_contract():
    app = create_app()
    client = app.test_client()

    response = client.get("/predict")

    assert response.status_code == 405


def test_base_config_attributes():
    assert hasattr(Config, "MLOPS_ENVIRONMENT")
    assert hasattr(Config, "FLASK_DEBUG")
    assert hasattr(Config, "MLOPS_MODEL_PATH")
    assert hasattr(Config, "MLOPS_MODEL_REQUIRED")
    assert hasattr(Config, "JSON_SORT_KEYS")


def test_development_config():
    assert DevelopmentConfig.MLOPS_ENVIRONMENT == "development"
    assert hasattr(DevelopmentConfig, "MLOPS_MODEL_PATH")
    assert hasattr(DevelopmentConfig, "MLOPS_MODEL_REQUIRED")


def test_production_config():
    assert ProductionConfig.MLOPS_ENVIRONMENT == "production"
    assert ProductionConfig.FLASK_DEBUG == "0"
    assert hasattr(ProductionConfig, "MLOPS_MODEL_PATH")
    assert hasattr(ProductionConfig, "MLOPS_MODEL_REQUIRED")


def test_configuration_factory():
    assert get_config_class("development") is DevelopmentConfig
    assert get_config_class("production") is ProductionConfig
    assert get_config_class("unknown") is DevelopmentConfig


def test_production_application_factory():
    app = create_app(ProductionConfig)

    assert app.config["MLOPS_ENVIRONMENT"] == "production"
    assert app.config["FLASK_DEBUG"] == "0"

    routes = {
        rule.rule
        for rule in app.url_map.iter_rules()
    }

    assert "/health" in routes
    assert "/predict" in routes


def test_development_application_factory():
    app = create_app(DevelopmentConfig)

    assert app.config["MLOPS_ENVIRONMENT"] == "development"

    routes = {
        rule.rule
        for rule in app.url_map.iter_rules()
    }

    assert "/health" in routes
    assert "/predict" in routes
