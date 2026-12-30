# IE7374 MLOps Labs
A collection of six MLOps lab assignments covering testing, APIs, containers, Airflow, MLflow, DVC, and GCP.
<!-- demo GIF: add docs/demo.gif here -->
```bash
git clone https://github.com/dreamerskymaster/IE7374LabsAjithSrikanth.git
```

## What it does
- **Lab 1**: Python calculator (`Power`, `Square Root`, `Average`) with `pytest` and `unittest` suites plus two GitHub Actions CI workflows.
- **Lab 2 & Lab 2 Proxy**: Iris species classifier with a FastAPI backend, Random Forest model, and Streamlit dashboard (Lab 2 Proxy is hosted at https://lab2flowerprediction.streamlit.app/).
- **Lab 3**: Three-stage Docker Compose pipeline (`data-generator`, `model-training`, `serving`) predicting CNC machining defects with scikit-learn RandomForest and a Flask web UI on port 5001.
- **Lab 4**: CNC defect detection pipeline orchestrated with Apache Airflow and tracked with MLflow across four models (RandomForest, XGBoost, LightGBM, Neural Net).
- **Lab 5**: Extends Lab 4 with TensorFlow Data Validation (TFDV), ML Metadata (MLMD) lineage dashboard, `GridSearchCV` tuning, and GCP Cloud Run deployment.
- **Lab 6**: Serverless CNC defect predictor on Cloud Functions (Gen 2) with DVC versioning backed by Google Cloud Storage and a BigQuery warehouse (`cnc_warehouse`).

## How it works
- **Stack**: Python, FastAPI, Streamlit, Flask, scikit-learn, XGBoost, LightGBM, Docker Compose, Apache Airflow, MLflow, TFDV, MLMD, DVC, BigQuery, Cloud Functions, and Cloud Run.
- `.github/workflows/`: `pytest_action.yml` and `unittest_action.yml` running Lab 1 checks.
- `Lab 1/`: `src/calculator.py` and `test/` suites.
- `Lab 2/` and `Lab 2 Proxy/`: `backend/src/main.py` (FastAPI), `backend/src/train.py`, and `frontend/src/Dashboard.py` (Streamlit).
- `Lab 3/`: `docker-compose.yml` and `src/` (`data_generator.py`, `model_training.py`, `main.py`, `templates/predict.html`).
- `Lab 4/` and `Lab 5/`: `dags/manufacturing_dag.py`, `src/` pipeline modules, `docker-compose.yml`, plus Lab 5 `deploy.sh`, `cleanup.sh`, `Dockerfile.serve`, and `src/lineage_dashboard.py`.
- `Lab 6/`: `dvc.yaml`, `run_pipeline.sh`, `src/` (including `warehouse_loader.py` and `data_quality.py`), `cloud_function/main.py`, and `tests/test_parity.py`.

## Run it locally
Lab 1 (testing):
```bash
cd "Lab 1"
pip install -r requirements.txt
pytest test/test_pytest.py
python3 -m unittest test/test_unittest.py
```

Lab 2 (run from repo root):
```bash
uvicorn "Lab 2.backend.src.main:app" --port 8000
streamlit run "Lab 2/frontend/src/Dashboard.py"
```

Lab 2 Proxy (run from repo root):
```bash
uvicorn "Lab 2 Proxy.backend.src.main:app" --port 8000
streamlit run "Lab 2 Proxy/frontend/src/Dashboard.py"
```

Lab 3 (Flask UI on `http://localhost:5001`):
```bash
cd "Lab 3"
docker compose up --build -d
```

Lab 4 (Airflow on `:8080`, MLflow on `:5001`):
```bash
cd "Lab 4"
docker compose up --build -d
```

Lab 5 (Airflow on `:8080`, MLflow on `:5001`, Lineage Dashboard on `:5003`):
```bash
cd "Lab 5"
docker compose up --build -d
```

Lab 6 (requires GCP CLI tools `gcloud`, `gsutil`, `bq`):
```bash
cd "Lab 6"
pip install -r requirements.txt
./run_pipeline.sh
```

See each lab folder's own `README.md` for full setup, ports, and cleanup steps.

## Project context
Coursework portfolio for **IE7374 - MLOps** taught by Prof. Ramin Mohammadi at Northeastern University.

## License
No license file yet. Distributed under the IE7374 course guidelines.

Built by [Ajith Srikanth](https://manufx.vercel.app) · [GitHub](https://github.com/dreamerskymaster)
