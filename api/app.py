"""
Flask API entrypoint for the Level 8 MLOps project.

The Flask application is created through the centralized application
factory in app/__init__.py.

Current status:
- /health is available.
- /predict is defined as a deployment contract.
- Real model loading is intentionally deferred.
"""

from app import create_app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
