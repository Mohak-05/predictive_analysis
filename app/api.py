from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

from .ml.service import CreditRiskService


METRIC_GUIDE = {
    "train_accuracy": "Share of correct predictions on the training set.",
    "test_accuracy": "Share of correct predictions on unseen test data.",
    "test_balanced_accuracy": "Average recall across both classes; robust under class imbalance.",
    "test_precision": "Of predicted high-risk loans, how many were truly high-risk.",
    "test_recall": "Of truly high-risk loans, how many the model captured.",
    "test_f1": "Harmonic mean of precision and recall.",
    "test_roc_auc": "Ranking quality across thresholds; higher is better.",
    "test_pr_auc": "Precision-recall area; useful with imbalanced classes.",
    "test_log_loss": "Probability calibration penalty; lower is better.",
    "test_brier_score": "Mean squared error of probabilities; lower is better.",
    "test_matthews_corrcoef": "Correlation-like quality score in [-1, 1].",
    "test_cohen_kappa": "Agreement corrected for chance.",
    "test_r2_probability": "R2-style fit between true outcomes and predicted probabilities.",
    "test_explained_variance_probability": "Explained variance for predicted probabilities.",
    "test_pseudo_r2_mcfadden": "Logistic pseudo-R2 relative to null baseline model.",
}


class ApplicantRequest(BaseModel):
    annual_inc: float = Field(..., ge=0)
    dti: float = Field(..., ge=0)
    delinq_2yrs: float = Field(..., ge=0)
    inq_last_6mths: float = Field(..., ge=0)
    revol_util: float = Field(..., ge=0)
    fico_range_low: float = Field(..., ge=300, le=850)
    open_acc: float = Field(..., ge=0)
    emp_length: Optional[str] = None
    verification_status: Literal["Verified", "Source Verified", "Not Verified"] = "Not Verified"


class SimulationRequest(ApplicantRequest):
    feature: Literal["annual_inc", "dti", "delinq_2yrs", "inq_last_6mths", "revol_util", "fico_range_low", "open_acc"]
    value: float


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_PATH = PROJECT_DIR / "data" / "accepted_2007_to_2018q4.csv" / "accepted_2007_to_2018Q4.csv"

service = CreditRiskService(data_path=DATA_PATH, nrows=50000)

app = FastAPI(title="Explainable Credit Risk", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "ui" / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "ui" / "templates"))


@app.on_event("startup")
def startup_train() -> None:
    service.ensure_trained()


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html", {})


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_trained": service.metrics is not None}


@app.get("/model/metrics")
def model_metrics() -> dict:
    service.ensure_trained()
    return {"metrics": service.metrics, "metric_guide": METRIC_GUIDE}


@app.get("/model/coefficients")
def model_coefficients() -> dict:
    service.ensure_trained()
    table = service.model.coefficient_table()
    return {"coefficients": table.to_dict(orient="records")}


@app.post("/predict")
def predict(payload: ApplicantRequest) -> dict:
    result = service.score(payload.model_dump())
    return result.to_dict()


@app.post("/simulate")
def simulate(payload: SimulationRequest) -> dict:
    base = payload.model_dump()
    feature = base.pop("feature")
    value = base.pop("value")

    base_result = service.score(base)

    changed = dict(base)
    changed[feature] = value
    simulated_result = service.score(changed)

    return {
        "base": base_result.to_dict(),
        "simulated": simulated_result.to_dict(),
        "changed_feature": feature,
        "changed_value": value,
    }
