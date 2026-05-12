"""Uplift models for causal ad optimization.

Standard ML predicts P(conversion). Uplift modeling predicts
P(conversion | treatment) - P(conversion | no treatment) — the
*causal effect* of showing an ad.

This distinction matters enormously in adtech:
- CTR model: "user X is likely to convert" → show ad to everyone likely to convert
- Uplift model: "user X converts MORE when shown an ad" → show ad only where it helps

Users who convert with or without the ad are "sure things" — spending budget
on them has zero ROI. The goal is to find "persuadable" users.

Meta calls this Conversion Lift. Amazon calls it Incremental Revenue.
Uber calls it Causal ML. Same idea, different names.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


FEATURE_COLS = ["hour_of_day", "day_of_week", "floor_price", "user_segment_enc", "category_enc", "device_enc"]


@dataclass
class UpliftScores:
    user_ids: list[str]
    uplift: np.ndarray           # predicted incremental effect
    p_treatment: np.ndarray      # P(convert | treatment=1)
    p_control: np.ndarray        # P(convert | treatment=0)
    qini_coefficient: float | None = None


class TLearner:
    """Two separate models: one for treatment group, one for control.

    Uplift = f_treatment(x) - f_control(x)

    Simple but effective when treatment/control groups are large enough.
    Variance can be high — see X-learner for improvement.
    """

    def __init__(self):
        self.treatment_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.control_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self._encoders: dict[str, LabelEncoder] = {}

    def _encode_features(self, df: list[dict], fit: bool = False) -> np.ndarray:
        cat_cols = ["user_segment", "category", "device"]
        for col in cat_cols:
            enc_col = f"{col}_enc"
            if fit:
                le = LabelEncoder()
                values = [r[col] for r in df]
                le.fit(values)
                self._encoders[col] = le
            le = self._encoders[col]
            for r in df:
                r[enc_col] = le.transform([r[col]])[0]

        return np.array([[r[col] for col in FEATURE_COLS] for r in df], dtype=np.float32)

    def fit(self, data: list[dict]) -> None:
        self._encode_features(data, fit=True)
        X = self._encode_features(data)
        y = np.array([r["outcome"] for r in data])
        t = np.array([r["treatment"] for r in data])

        self.treatment_model.fit(X[t == 1], y[t == 1])
        self.control_model.fit(X[t == 0], y[t == 0])

    def predict_uplift(self, data: list[dict]) -> UpliftScores:
        X = self._encode_features(data)
        p1 = self.treatment_model.predict_proba(X)[:, 1]
        p0 = self.control_model.predict_proba(X)[:, 1]
        return UpliftScores(
            user_ids=[r["user_id"] for r in data],
            uplift=p1 - p0,
            p_treatment=p1,
            p_control=p0,
        )


class XLearner:
    """Kunzel et al. (2019) X-learner — better when treatment/control are imbalanced.

    Step 1: Fit outcome models on each group (same as T-learner)
    Step 2: Estimate individual treatment effects using cross-predictions
    Step 3: Combine with propensity-weighted average
    """

    def __init__(self):
        self.mu0 = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.mu1 = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.tau0 = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.tau1 = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.propensity = GradientBoostingClassifier(n_estimators=50, random_state=42)
        self._encoders: dict[str, LabelEncoder] = {}

    def _encode(self, df: list[dict], fit: bool = False) -> np.ndarray:
        cat_cols = ["user_segment", "category", "device"]
        for col in cat_cols:
            enc_col = f"{col}_enc"
            if fit:
                le = LabelEncoder()
                le.fit([r[col] for r in df])
                self._encoders[col] = le
            le = self._encoders[col]
            for r in df:
                r[enc_col] = le.transform([r[col]])[0]
        return np.array([[r[c] for c in FEATURE_COLS] for r in df], dtype=np.float32)

    def fit(self, data: list[dict]) -> None:
        self._encode(data, fit=True)
        X = self._encode(data)
        y = np.array([r["outcome"] for r in data])
        t = np.array([r["treatment"] for r in data])

        X0, X1 = X[t == 0], X[t == 1]
        y0, y1 = y[t == 0], y[t == 1]

        self.mu0.fit(X0, y0)
        self.mu1.fit(X1, y1)

        # Imputed treatment effects
        d1 = y1 - self.mu0.predict_proba(X1)[:, 1]  # effect on treated
        d0 = self.mu1.predict_proba(X0)[:, 1] - y0  # effect on control

        self.tau1.fit(X1, (d1 > 0).astype(int))
        self.tau0.fit(X0, (d0 > 0).astype(int))
        self.propensity.fit(X, t)

    def predict_uplift(self, data: list[dict]) -> UpliftScores:
        X = self._encode(data)
        g = self.propensity.predict_proba(X)[:, 1]
        tau1_pred = self.tau1.predict_proba(X)[:, 1]
        tau0_pred = self.tau0.predict_proba(X)[:, 1]

        uplift = g * tau0_pred + (1 - g) * tau1_pred
        return UpliftScores(
            user_ids=[r["user_id"] for r in data],
            uplift=uplift,
            p_treatment=tau1_pred,
            p_control=tau0_pred,
        )


def qini_coefficient(
    y_true: np.ndarray,
    uplift_scores: np.ndarray,
    treatment: np.ndarray,
) -> float:
    """Qini coefficient: area between uplift curve and random baseline.

    The uplift equivalent of AUC — measures how well the model
    ranks users by incremental impact.
    """
    n = len(y_true)
    order = np.argsort(-uplift_scores)
    y_sorted = y_true[order]
    t_sorted = treatment[order]

    n_treatment = np.cumsum(t_sorted)
    n_control = np.cumsum(1 - t_sorted)

    gains_treatment = np.cumsum(y_sorted * t_sorted)
    gains_control = np.cumsum(y_sorted * (1 - t_sorted))

    with np.errstate(divide="ignore", invalid="ignore"):
        uplift_curve = np.where(
            n_control > 0,
            gains_treatment - gains_control * (n_treatment / np.maximum(n_control, 1)),
            0.0,
        )

    random_baseline = uplift_curve[-1] * np.arange(1, n + 1) / n
    # Normalize by n² so the coefficient is scale-invariant across dataset sizes.
    # A random model converges to 0; a perfect model to a positive constant.
    qini = np.trapezoid(uplift_curve - random_baseline) / (n ** 2)
    return float(qini)
