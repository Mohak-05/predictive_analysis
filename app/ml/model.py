from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .constants import FEATURE_COLUMNS, HIGH_RISK_STATUSES


class InterpretableCreditRiskModel:
    """Glass-box logistic regression with transparent coefficients."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.feature_columns = FEATURE_COLUMNS.copy()
        self.pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    @staticmethod
    def _build_target(df: pd.DataFrame) -> pd.Series:
        return df["loan_status"].isin(HIGH_RISK_STATUSES).astype(int)

    def fit(self, df: pd.DataFrame) -> Dict[str, float]:
        train_df = df.dropna(subset=["loan_status"]).copy()
        X = train_df[self.feature_columns]
        y = self._build_target(train_df)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=self.random_state,
            stratify=y,
        )

        self.pipeline.fit(X_train, y_train)
        train_prob = self.pipeline.predict_proba(X_train)[:, 1]
        test_prob = self.pipeline.predict_proba(X_test)[:, 1]
        train_pred = (train_prob >= 0.5).astype(int)
        test_pred = (test_prob >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel()

        baseline_prob = np.full(shape=len(y_test), fill_value=float(np.mean(y_train)))
        ll_model = log_loss(y_test, test_prob, labels=[0, 1])
        ll_null = log_loss(y_test, baseline_prob, labels=[0, 1])
        pseudo_r2_mcfadden = 1.0 - (ll_model / ll_null) if ll_null > 0 else 0.0

        return {
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "train_positive_rate": float(np.mean(y_train)),
            "test_positive_rate": float(np.mean(y_test)),
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "test_accuracy": float(accuracy_score(y_test, test_pred)),
            "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
            "test_precision": float(precision_score(y_test, test_pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, test_pred, zero_division=0)),
            "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
            "test_pr_auc": float(average_precision_score(y_test, test_prob)),
            "test_log_loss": float(ll_model),
            "test_brier_score": float(brier_score_loss(y_test, test_prob)),
            "test_matthews_corrcoef": float(matthews_corrcoef(y_test, test_pred)),
            "test_cohen_kappa": float(cohen_kappa_score(y_test, test_pred)),
            "test_r2_probability": float(r2_score(y_test, test_prob)),
            "test_explained_variance_probability": float(explained_variance_score(y_test, test_prob)),
            "test_pseudo_r2_mcfadden": float(pseudo_r2_mcfadden),
            "confusion_matrix_tn": int(tn),
            "confusion_matrix_fp": int(fp),
            "confusion_matrix_fn": int(fn),
            "confusion_matrix_tp": int(tp),
        }

    def predict_proba(self, applicant_df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(applicant_df[self.feature_columns])[:, 1]

    def coefficient_table(self) -> pd.DataFrame:
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        coef = clf.coef_.ravel()
        return pd.DataFrame(
            {
                "feature": self.feature_columns,
                "coefficient": coef,
                "abs_coefficient": np.abs(coef),
                "odds_ratio_per_std": np.exp(coef),
                "direction": np.where(coef >= 0, "increases risk", "decreases risk"),
            }
        ).sort_values("abs_coefficient", ascending=False)

    def decision_logit(self, applicant_df: pd.DataFrame) -> np.ndarray:
        X = applicant_df[self.feature_columns]
        X_imp = self.pipeline.named_steps["imputer"].transform(X)
        X_scaled = self.pipeline.named_steps["scaler"].transform(X_imp)
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        return X_scaled @ clf.coef_.ravel() + clf.intercept_[0]
