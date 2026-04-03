from __future__ import annotations

import numpy as np
import pandas as pd


class PersonalizedThresholdEngine:
    """Dynamic thresholds from income stability and employment regularity."""

    @staticmethod
    def _employment_stability_score(emp_length_value: object) -> float:
        if pd.isna(emp_length_value):
            return 0.5

        text = str(emp_length_value).strip().lower()
        if text in {"10+ years", "10+"}:
            return 1.0
        if "< 1" in text:
            return 0.2

        digits = "".join(ch for ch in text if ch.isdigit())
        if not digits:
            return 0.5

        years = int(digits)
        return float(np.clip(years / 10.0, 0.1, 1.0))

    @staticmethod
    def _income_stability_score(row: pd.Series) -> float:
        verification = str(row.get("verification_status", "")).strip().lower()
        annual_inc = (
            float(row.get("annual_inc", np.nan))
            if not pd.isna(row.get("annual_inc", np.nan))
            else np.nan
        )

        verification_score = 1.0 if verification in {"verified", "source verified"} else 0.6
        income_score = 1.0 if not np.isnan(annual_inc) and annual_inc >= 90000 else 0.7
        employment_score = PersonalizedThresholdEngine._employment_stability_score(row.get("emp_length", np.nan))

        return float(0.4 * verification_score + 0.35 * income_score + 0.25 * employment_score)

    @staticmethod
    def get_threshold(row: pd.Series, base_threshold: float = 0.5) -> float:
        stability = PersonalizedThresholdEngine._income_stability_score(row)

        delta = (stability - 0.7) * 0.15
        personalized = base_threshold + delta
        return float(np.clip(personalized, 0.35, 0.65))
