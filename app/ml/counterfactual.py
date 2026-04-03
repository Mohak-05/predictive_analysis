from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .model import InterpretableCreditRiskModel


class CounterfactualLayer:
    """What-if simulation for minimum change to move below risk threshold."""

    ACTIONABLE_RULES = {
        "dti": "decrease",
        "annual_inc": "increase",
        "inq_last_6mths": "decrease",
    }

    @staticmethod
    def _logit(p: float) -> float:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    @staticmethod
    def minimum_single_feature_change(
        model: InterpretableCreditRiskModel,
        applicant_row: pd.Series,
        target_threshold: float,
    ) -> Optional[Dict[str, object]]:
        options = CounterfactualLayer.ranked_action_options(
            model=model,
            applicant_row=applicant_row,
            target_threshold=target_threshold,
            max_options=1,
        )
        if not options:
            return None
        return options[0]

    @staticmethod
    def ranked_action_options(
        model: InterpretableCreditRiskModel,
        applicant_row: pd.Series,
        target_threshold: float,
        max_options: int = 3,
    ) -> List[Dict[str, object]]:
        row_df = pd.DataFrame([applicant_row])
        current_logit = float(model.decision_logit(row_df)[0])
        target_logit = CounterfactualLayer._logit(target_threshold)
        delta_logit_needed = target_logit - current_logit

        if delta_logit_needed >= 0:
            return [
                {
                    "message": "Applicant is already under the target boundary.",
                    "required_delta": 0.0,
                    "required_percent_change": 0.0,
                }
            ]

        scaler: StandardScaler = model.pipeline.named_steps["scaler"]
        coefs = model.pipeline.named_steps["clf"].coef_.ravel()
        idx_map = {f: i for i, f in enumerate(model.feature_columns)}

        options: List[Dict[str, object]] = []
        for feature, direction in CounterfactualLayer.ACTIONABLE_RULES.items():
            if feature not in idx_map:
                continue

            j = idx_map[feature]
            w = coefs[j]
            if abs(w) < 1e-10:
                continue

            scale = scaler.scale_[j]
            raw_delta = (delta_logit_needed * scale) / w

            if direction == "decrease" and raw_delta > 0:
                continue
            if direction == "increase" and raw_delta < 0:
                continue

            current_val = applicant_row.get(feature, np.nan)
            if pd.isna(current_val):
                continue

            new_val = float(current_val + raw_delta)
            if feature in {"dti", "revol_util", "annual_inc", "inq_last_6mths"}:
                new_val = max(0.0, new_val)

            pct_change = abs(raw_delta) / max(abs(float(current_val)), 1e-6)

            options.append(
                {
                    "feature": feature,
                    "current_value": float(current_val),
                    "recommended_value": float(new_val),
                    "required_delta": float(raw_delta),
                    "required_percent_change": float(pct_change * 100),
                    "action": "increase" if raw_delta > 0 else "decrease",
                }
            )

        if not options:
            return []

        options.sort(key=lambda x: x["required_percent_change"])
        return options[:max_options]

    @staticmethod
    def prescriptive_analysis(
        model: InterpretableCreditRiskModel,
        applicant_row: pd.Series,
        target_threshold: float,
    ) -> Dict[str, object]:
        options = CounterfactualLayer.ranked_action_options(
            model=model,
            applicant_row=applicant_row,
            target_threshold=target_threshold,
            max_options=3,
        )

        if not options:
            return {
                "summary": "No feasible single-feature prescriptive action was found.",
                "primary_action": None,
                "alternative_actions": [],
            }

        primary = options[0]
        if "feature" in primary:
            summary = (
                f"Best action: {primary['action']} {primary['feature']} from "
                f"{primary['current_value']:.2f} to {primary['recommended_value']:.2f}."
            )
        else:
            summary = str(primary.get("message", "Profile is already below threshold."))

        return {
            "summary": summary,
            "primary_action": primary,
            "alternative_actions": options[1:],
        }
