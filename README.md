![Level 8 MLOps project cover](./Level%208.png?raw=true)

# Level 8 — Bank Marketing MLOps Pipeline

This project trains a binary classifier on the UCI Bank Marketing dataset to predict whether a client subscribes to a term deposit. DVC tracks the processed dataset and training stage. The scikit-learn pipeline preprocesses numeric and categorical features and fits a logistic regression model. MLflow records the run, dataset fingerprint, evaluation metrics, and model.

The Dockerized Flask service exposes a health check and a prediction endpoint contract. Model loading and inference are pending.

## System architecture

```mermaid
flowchart TD
  N1["`**Restore the tracked Bank Marketing data**
DVC identifies the processed training CSV, and params.yaml specifies the split settings.`"]
  N2["`**Fit and evaluate the classification pipeline**
The pipeline fits preprocessing and logistic regression on training rows and measures performance on validation and test rows.`"]
  N3["`**Save the model and log the experiment**
The pipeline writes model files and metadata and records the run and metrics in MLflow.`"]
  N4["`**Start the containerized Flask service**
Docker Compose runs the Flask application through Gunicorn.`"]
  N5["`**Check the service or request a prediction**
GET /health reports service status. POST /predict returns HTTP 503 until inference is connected.`"]
  N6["`**Run repository checks in GitHub Actions**
On pushes and pull requests targeting main, CI validates configuration and Python source and runs pytest.`"]
  N1 --> N2
  N2 --> N3
  N4 --> N5
```

The training stage fits numeric imputation and scaling, categorical imputation and one-hot encoding, and a logistic regression classifier. The Docker service exposes a health check and a prediction contract. Connecting the saved model to the Flask service is still pending.

## Docker quick start

With Docker and Docker Compose installed, run these commands from a terminal:

```bash
git clone https://github.com/Get-AZ/Level_8_MLOps_Project.git
cd Level_8_MLOps_Project
docker compose up --build
```

In a second terminal, check the API:

```bash
curl http://localhost:8000/health
curl -i -X POST http://localhost:8000/predict
```

On Windows PowerShell, use `curl.exe` for these requests.

| Endpoint | Expected behavior |
| --- | --- |
| `GET /health` | HTTP 200 with `status: ok`, `model_available: false`, and `prediction_ready: false`. |
| `POST /predict` | HTTP 503 with `status: deferred`. |

Run `docker compose down` from the repository directory to stop the service. The container configuration is in [docker-compose.yml](docker-compose.yml) and [Dockerfile](Dockerfile).

## Training and evaluation

Use Python 3.12 and install the dependencies with `python -m pip install -r requirements.txt`.

1. Restore the processed dataset to `data/processed/training_data.csv`. The repository includes a [DVC pointer](data/processed/training_data.csv.dvc), and the [committed DVC configuration](.dvc/config) has no remote. A fresh clone needs access to the original DVC cache or a configured remote containing the tracked file. With that access, restore the file with `dvc checkout data/processed/training_data.csv.dvc` from the local cache or `dvc pull data/processed/training_data.csv.dvc` from the remote.
2. From the repository root, create the MLflow tracking directory and experiment once. The training script expects the experiment in `mlflow_tracking/mlflow.db`.

   ```bash
   python -c "from pathlib import Path; Path('mlflow_tracking').mkdir(exist_ok=True)"
   mlflow experiments create --experiment-name Level_8_MLOps --tracking-uri sqlite:///mlflow_tracking/mlflow.db
   ```

3. Run the [DVC training stage](dvc.yaml) with `dvc repro train`. The pipeline uses stratified train, validation, and test splits. Split sizes and the split seed are defined in [params.yaml](params.yaml).
4. Read `models/training_metadata.json` or examine the MLflow run for validation and test accuracy, precision, recall, F1, and ROC-AUC. The training code also saves a model under `models/production_classifier/`.

## Project status

| Component | Status on `main` |
| --- | --- |
| Training and tracking | DVC training stage, scikit-learn preprocessing and classification, dataset fingerprinting, and MLflow metrics and model logging. [Training code](src/pipelines/train.py) |
| Containerized API | Flask runs through Gunicorn. The service health check is available and model inference is pending. [API routes](app/routes.py) |
| Continuous integration | GitHub Actions checks configuration and Python source and runs pytest on pushes and pull requests targeting `main`. [CI workflow](.github/workflows/ci.yml) |
| Production operations | Live deployment, operational monitoring, and automated retraining are outside the workflow documented here. |

## License

[MIT](LICENSE)
