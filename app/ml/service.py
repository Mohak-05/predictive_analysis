from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import joblib

from .counterfactual import CounterfactualLayer
from .data import load_lending_club_data
from .explainability import ExplainabilityLayer
from .model import InterpretableCreditRiskModel
from .reliability import ReliabilityLayer
from .schemas import PredictionResult
from .thresholds import PersonalizedThresholdEngine


class CreditRiskService:
    ARTIFACT_VERSION = 2

    def __init__(self, data_path: str | Path, nrows: int = 50000, artifact_path: str | Path | None = None):
        self.data_path = str(data_path)
        self.nrows = nrows
        self.model = InterpretableCreditRiskModel(random_state=42)
        self.metrics: Optional[Dict[str, float]] = None
        self.artifact_path = Path(artifact_path) if artifact_path is not None else Path(__file__).resolve().parents[2] / "artifacts" / "credit_risk_model.joblib"

    def _save_artifact(self) -> None:
        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "version": self.ARTIFACT_VERSION,
                "model": self.model,
                "metrics": self.metrics,
            },
            self.artifact_path,
        )

    def load_artifact(self) -> bool:
        if not self.artifact_path.exists():
            return False

        artifact = joblib.load(self.artifact_path)
        if artifact.get("version") != self.ARTIFACT_VERSION:
            return False

        self.model = artifact["model"]
        self.metrics = artifact.get("metrics")
        return True

    def train(self) -> Dict[str, float]:
        df = load_lending_club_data(self.data_path, nrows=self.nrows)
        self.metrics = self.model.fit(df)
        self._save_artifact()
        return self.metrics

    def ensure_trained(self) -> None:
        if self.metrics is not None:
            return

        if self.load_artifact():
            return

        self.train()

    def score(self, applicant: Dict[str, object]) -> PredictionResult:
        self.ensure_trained()

        applicant_row = pd.Series(applicant)
        applicant_df = pd.DataFrame([applicant_row])

        prob = float(self.model.predict_proba(applicant_df)[0])
        threshold = PersonalizedThresholdEngine.get_threshold(applicant_row)
        label = "High Risk" if prob >= threshold else "Low Risk"

        completeness = ReliabilityLayer.data_completeness(applicant_row, self.model.feature_columns)
        reliability_label, reliability_details = ReliabilityLayer.reliability_label(prob, threshold, completeness)

        explanation_bundle = ExplainabilityLayer.local_explanation_bundle(
            model=self.model,
            applicant_row=applicant_row,
            top_k=5,
        )
        explanation = explanation_bundle["explanation"]
        top_contributors = explanation_bundle["top_contributors"]
        reason_codes = explanation_bundle["reason_codes"]

        counterfactual = None
        prescriptive_analysis = {
            "summary": "No prescriptive change needed; applicant is already classified as Low Risk.",
            "primary_action": None,
            "alternative_actions": [],
        }
        if label == "High Risk":
            counterfactual = CounterfactualLayer.minimum_single_feature_change(
                model=self.model,
                applicant_row=applicant_row,
                target_threshold=threshold,
            )
            prescriptive_analysis = CounterfactualLayer.prescriptive_analysis(
                model=self.model,
                applicant_row=applicant_row,
                target_threshold=threshold,
            )

        return PredictionResult(
            risk_probability=prob,
            risk_label=label,
            threshold_used=threshold,
            reliability_label=reliability_label,
            reliability_details=reliability_details,
            local_explanation=explanation,
            top_contributors=top_contributors,
            reason_codes=reason_codes,
            counterfactual=counterfactual,
            prescriptive_analysis=prescriptive_analysis,
        )
