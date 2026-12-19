# PhishGuard AI

PhishGuard AI is a phishing-detection application with a React web interface and a FastAPI backend. It classifies URLs and email content using machine-learning models and provides SHAP-based explanations.

## Features

- Predict whether a URL is phishing or legitimate.
- Analyze an email using its subject, sender, and body.
- Request feature-based explanations for URL and email predictions.
- Access the API health check and interactive API documentation.

## Tech stack

- **Frontend:** React, Vite
- **Backend:** Python, FastAPI
- **ML:** scikit-learn, XGBoost, SHAP

## Repository contents and large files

Raw and processed datasets under `data/raw/` and `data/processed/`, and trained `.joblib` models under `models/`, are excluded from Git because of their size. They are not included when you clone this repository.

The API requires these model files in `models/` before it can start:

- `email_xgboost.joblib`
- `multidataset_url_xgboost.joblib`

Obtain these model artifacts separately, or generate them from your datasets. The training scripts expect prepared data at:

- Email: `data/processed/champa_email_features.parquet`
- URL: `data/processed/phiusiil_url_features.parquet`
- URL: `data/processed/fed_url_features_train.parquet`
- URL: `data/processed/fed_url_features_test.parquet`

After preparing those files, run the relevant scripts from the repository root:

```bash
python ml/training/train_email_models.py
python ml/training/train_multidataset_url.py
```

The scripts write model artifacts to `models/`. Dataset acquisition and preparation are not automated by these commands; see the loaders and preprocessing code under `ml/data/` and feature code under `ml/features/`.

## Run locally

### Backend

Use Python 3.12 and create a virtual environment from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install uvicorn shap
```

Make sure the two required model files listed above are present, then start the API:

```powershell
python -m uvicorn api.main:app --reload
```

The API runs at `http://127.0.0.1:8000`. Interactive documentation is at `http://127.0.0.1:8000/docs`.

### Frontend

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Vite serves the frontend at `http://localhost:5173`. The frontend calls the API at `http://127.0.0.1:8000`.

## Run checks locally

Install the development dependencies and run the API tests from the repository root:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Build the frontend to verify it compiles:

```powershell
cd frontend
npm ci
npm run build
```

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Check API status |
| `POST` | `/predict/url` | Classify a URL |
| `POST` | `/predict/email` | Classify an email |
| `POST` | `/explain/url` | Explain a URL prediction |
| `POST` | `/explain/email` | Explain an email prediction |

Example URL request:

```json
{
  "url": "https://example.com"
}
```

Example email request:

```json
{
  "subject": "Please review your account",
  "sender": "security@example.com",
  "body": "Sign in to verify your account."
}
```

## Project layout

```text
api/          FastAPI application and routes
backend/      Backend package
data/         Evaluation outputs; raw and processed data are local-only
docs/         Project documentation
frontend/     React and Vite application
ml/data/      Dataset loaders and preprocessing
ml/features/  Feature extraction
ml/training/  Model training scripts
ml/evaluation/Model evaluation and robustness analysis
ml/explainability/SHAP explanation scripts
models/       Local trained models; excluded from Git
notebooks/    Exploratory and evaluation notebooks
tests/        Test directory
```

## Maintainer

Maintained by [@kumarayush2552-boot](https://github.com/kumarayush2552-boot).
