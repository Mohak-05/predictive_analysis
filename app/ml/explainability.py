from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .model import InterpretableCreditRiskModel


class ExplainabilityLayer:
    """Local feature attribution with human-readable rationale."""

    ACTION_HINTS = {
        "dti": "Reduce monthly debt obligations or increase verified income.",
        "annual_inc": "Increase stable income or submit stronger income documentation.",
        "delinq_2yrs": "Avoid new missed payments to improve delinquency history.",
        "inq_last_6mths": "Limit hard credit checks in the near term.",
        "revol_util": "Lower revolving balance utilization, ideally below 30%.",
        "fico_range_low": "Improve repayment consistency to lift your FICO range.",
        "open_acc": "Maintain healthy account mix and avoid unnecessary new accounts.",
    }

    @staticmethod
    def _human_phrase(feature: str, value: float, contribution: float) -> str:
        if feature == "dti":
            return "DTI ratio above 35%" if value >= 35 else "DTI ratio"
        if feature == "annual_inc":
            return "lower annual income" if contribution > 0 else "strong annual income"
        if feature == "delinq_2yrs":
            return "recent delinquencies"
        if feature == "inq_last_6mths":
            return "many recent credit inquiries"
        if feature == "revol_util":
            return "high revolving credit utilization"
        if feature == "fico_range_low":
            return "FICO band"
        return feature.replace("_", " ")

    @staticmethod
    def _evidence_statement(feature: str, value: float) -> str:
        if np.isnan(value):
            return "Input not provided; imputed from historical median."

        if feature == "dti":
            return f"DTI is {value:.1f}%"
        if feature == "annual_inc":
            return f"Annual income is {value:.0f}"
        if feature == "delinq_2yrs":
            return f"Delinquencies over 2 years: {value:.0f}"
        if feature == "inq_last_6mths":
            return f"Hard inquiries in 6 months: {value:.0f}"
        if feature == "revol_util":
            return f"Revolving utilization is {value:.1f}%"
        if feature == "fico_range_low":
            return f"Lower FICO band is {value:.0f}"
        if feature == "open_acc":
            return f"Open accounts: {value:.0f}"
        return f"Value is {value:.3f}"

    @staticmethod
    def local_explanation_bundle(
        model: InterpretableCreditRiskModel,
        applicant_row: pd.Series,
        top_k: int = 5,
    ) -> Dict[str, object]:
        applicant_df = pd.DataFrame([applicant_row])
        X_imp = model.pipeline.named_steps["imputer"].transform(applicant_df[model.feature_columns])
        X_scaled = model.pipeline.named_steps["scaler"].transform(X_imp)
        coefs = model.pipeline.named_steps["clf"].coef_.ravel()

        contributions = coefs * X_scaled[0]
        feature_contrib = list(zip(model.feature_columns, contributions))
        feature_contrib.sort(key=lambda t: abs(t[1]), reverse=True)
        top = [(feature, float(value)) for feature, value in feature_contrib[:top_k]]

        denom = float(sum(abs(value) for _, value in top)) or 1.0
        reason_codes: List[Dict[str, object]] = []
        phrases: List[str] = []

        for feat, contrib in top:
            value = applicant_row.get(feat, np.nan)
            raw_val = float(value) if not pd.isna(value) else np.nan
            impact_share = float(abs(contrib) / denom)
            direction = "risk_up" if contrib > 0 else "risk_down"

            phrase = ExplainabilityLayer._human_phrase(feat, raw_val, contrib)
            phrases.append(phrase)

            reason_codes.append(
                {
                    "feature": feat,
                    "contribution": float(contrib),
                    "impact_share": impact_share,
                    "effect": direction,
                    "evidence": ExplainabilityLayer._evidence_statement(feat, raw_val),
                    "action_hint": ExplainabilityLayer.ACTION_HINTS.get(feat, "No specific action hint available."),
                }
            )

        if phrases:
            explanation = "Primary drivers of this risk score are: " + ", ".join(phrases[:3]) + "."
        else:
            explanation = "Risk score explanation is unavailable due to missing input features."

        return {
            "explanation": explanation,
            "top_contributors": top,
            "reason_codes": reason_codes,
        }

    @staticmethod
    def local_attribution(
        model: InterpretableCreditRiskModel,
        applicant_row: pd.Series,
        top_k: int = 3,
    ) -> Tuple[str, List[Tuple[str, float]]]:
        bundle = ExplainabilityLayer.local_explanation_bundle(
            model=model,
            applicant_row=applicant_row,
            top_k=top_k,
        )
        return bundle["explanation"], bundle["top_contributors"]
