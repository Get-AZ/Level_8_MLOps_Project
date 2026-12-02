![Level 8 Production MLOps](./Level%208.png?raw=true)

# Level 8 — Production MLOps Machine Learning System

## System Architecture

```mermaid
flowchart TD
  N1["Versioned data"]
  N2["Validate and prepare"]
  N3["Train and evaluate"]
  N4["Model artifact"]
  N5["API container"]
  N6["MLflow tracking"]
  N7["CI tests"]
  N8["Deployment and monitoring"]
  N1 --> N2
  N2 --> N3
  N3 --> N4
  N4 --> N5
  N3 --> N6
  N5 --> N7
  N7 --> N8
```

This diagram follows the documented MLOps lifecycle, including the intended deployment and monitoring stages.

## Project ID

Level_8_MLOps_Project

## Overview

This project demonstrates an end-to-end production-oriented
Machine Learning Operations (MLOps) lifecycle.

The system integrates data versioning, experiment tracking,
model management, API serving, containerization, automated
testing, CI/CD, deployment, and monitoring.

## Technology Stack

- Python
- pandas
- NumPy
- scikit-learn
- FastAPI
- Uvicorn
- Flask
- Pydantic
- MLflow
- DVC
- pytest
- Docker
- Git
- GitHub
- GitHub Actions

## MLOps Lifecycle

1. Data Collection
2. Data Versioning
3. Data Validation
4. Data Preprocessing
5. Feature Engineering
6. Model Training
7. Experiment Tracking
8. Model Evaluation
9. Model Versioning
10. API Deployment
11. Containerization
12. Automated Testing
13. CI/CD Automation
14. Production Deployment
15. Model Monitoring
16. System Monitoring
17. Retraining

## Project Status

MLOps project foundation and environment setup are in progress.

## License

MIT License
