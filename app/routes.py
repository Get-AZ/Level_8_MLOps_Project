"""
Flask API route contract.

Prediction execution remains deferred until a real model artifact
and compatible input schema are available.
"""

from flask import jsonify


def health_response():
    return jsonify({
        "status": "ok",
        "service": "Level 8 MLOps Flask API",
        "model_available": False,
        "prediction_ready": False
    })


def prediction_unavailable_response():
    return jsonify({
        "status": "deferred",
        "message": "Prediction is unavailable until a trained model artifact exists."
    }), 503


def register_routes(app):
    """
    Register the Level 8 MLOps Flask API routes.

    Real model inference remains intentionally deferred.
    """

    @app.route("/health", methods=["GET"])
    def health():
        return health_response()

    @app.route("/predict", methods=["POST"])
    def predict():
        return prediction_unavailable_response()
