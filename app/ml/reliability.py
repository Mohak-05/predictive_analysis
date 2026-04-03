from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd


class ReliabilityLayer:
    """Prediction reliability from threshold margin and data completeness."""

    @staticmethod
    def data_completeness(row: pd.Series, required_features: List[str]) -> float:
        missing = row[required_features].isna().sum()
        return float(1.0 - (missing / len(required_features)))

    @staticmethod
    def reliability_label(
        probability: float,
        threshold: float,
        completeness: float,
    ) -> Tuple[str, Dict[str, float]]:
        margin = abs(probability - threshold)

        if margin >= 0.20 and completeness >= 0.90:
            label = "High"
        elif margin >= 0.10 and completeness >= 0.75:
            label = "Medium"
        else:
            label = "Low"

        return label, {
            "decision_margin": float(margin),
            "data_completeness": float(completeness),
            "threshold": float(threshold),
            "probability": float(probability),
        }
