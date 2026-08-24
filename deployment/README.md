# Flask Deployment Contract

## Current Status

The Flask deployment skeleton has been established.

### Implemented

- Flask application factory
- `/health` endpoint
- `/predict` endpoint contract
- Deployment configuration boundary
- Model-loading boundary

### Deferred

Real model loading and prediction remain deferred because the project
currently contains:

- no real dataset
- no training implementation
- no trained model artifact

## API Contract

### GET /health

Returns service availability and model readiness.

### POST /predict

The endpoint exists as the production API contract but currently
returns HTTP 503 until a compatible trained model artifact exists.

## Architecture

Client
    |
    v
Flask API
    |
    +---- /health
    |
    +---- /predict
    |
    v
Model Loading Layer
    |
    v
Trained Model Artifact

## Safety

This step does not train a model, create a model artifact, or invent
prediction logic.
