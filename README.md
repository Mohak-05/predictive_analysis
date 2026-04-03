# Explainable Credit-Risk Scoring Prototype

Production-style prototype with:

- Interpretable logistic regression risk model
- Local feature attribution explanations
- Reliability labeling from decision margin and completeness
- Counterfactual what-if recommendations
- Personalized dynamic thresholds
- FastAPI backend + minimalist interactive UI

## Project Structure

- `app/ml/` core ML layers
- `app/api.py` REST + UI routes
- `app/ui/templates/index.html` UI template
- `app/ui/static/` CSS/JS assets
- `credit_risk_explainable_pipeline.py` CLI demo runner

## Setup

1. Activate your virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Web App

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000.

On first launch, the app trains the model and saves it to `artifacts/credit_risk_model.joblib`. Later launches reuse that pretrained artifact automatically.

## Run CLI Demo

```bash
python credit_risk_explainable_pipeline.py
```
