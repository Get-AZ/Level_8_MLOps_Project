"""
Flask application factory.

Configuration is loaded through app.config and environment variables.
"""

from flask import Flask

from .config import Config


def create_app(config_class=Config):
    """
    Create and configure the Flask application.
    """

    app = Flask(__name__)

    # Load project configuration into Flask's application config.
    app.config.from_object(config_class)

    # Register application routes.
    from .routes import register_routes
    register_routes(app)

    return app
