"""
Central Flask configuration for the Level 8 MLOps project.

Configuration is controlled through environment variables with safe
defaults for development and validation.

Real secrets must never be stored in this file.
"""

import os
from pathlib import Path


PROJECT_ROOT = Path(
    os.environ.get(
        "MLOPS_PROJECT_ROOT",
        Path(__file__).resolve().parents[1],
    )
).resolve()


class Config:
    """
    Base Flask/MLOps configuration.

    Environment variables override safe defaults.
    """

    MLOPS_ENVIRONMENT = os.getenv(
        "MLOPS_ENVIRONMENT",
        "development",
    )

    FLASK_DEBUG = os.getenv(
        "FLASK_DEBUG",
        "0",
    )

    MLOPS_MODEL_PATH = os.getenv(
        "MLOPS_MODEL_PATH",
        "",
    )

    MLOPS_MODEL_REQUIRED = os.getenv(
        "MLOPS_MODEL_REQUIRED",
        "0",
    )

    # Keep Flask JSON responses predictable.
    JSON_SORT_KEYS = False


class DevelopmentConfig(Config):
    """Development configuration."""

    MLOPS_ENVIRONMENT = "development"


class ProductionConfig(Config):
    """Production configuration."""

    MLOPS_ENVIRONMENT = "production"
    FLASK_DEBUG = "0"


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
}


def get_config_class(environment=None):
    """
    Return the configuration class for the requested environment.
    """

    environment = (
        environment
        or os.getenv("MLOPS_ENVIRONMENT", "development")
    ).lower()

    return CONFIG_MAP.get(environment, DevelopmentConfig)
