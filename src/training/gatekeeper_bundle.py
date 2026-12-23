"""Reusable Gatekeeper inference bundle, calibration, Risk-Coverage, and SHAP utilities."""

from dataclasses import dataclass
from typing import Any

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
import shap

from src.features.pick_perspective import META_FEATURE_COLUMNS

DISCARD_RATES: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50)


@dataclass(frozen=True)
class GatekeeperThresholds:
    """Decision and uncertainty thresholds calibrated during training."""

    caution_risk_threshold: float
    reject_risk_threshold: float
    uncertainty_high_max: float
    uncertainty_medium_max: float


def assign_decision(failure_risk_score: float, thresholds: GatekeeperThresholds) -> str:
    """Map calibrated failure risk probability to Gatekeeper action."""
    if failure_risk_score >= thresholds.reject_risk_threshold:
        return "REJECTED"
    if failure_risk_score >= thresholds.caution_risk_threshold:
        return "CAUTION"
    return "APPROVED"


def assign_confidence_band(uncertainty_std: float, thresholds: GatekeeperThresholds) -> str:
    """Map bootstrap ensemble prediction std to High/Medium/Low confidence band."""
    if uncertainty_std <= thresholds.uncertainty_high_max:
        return "High"
    if uncertainty_std <= thresholds.uncertainty_medium_max:
        return "Medium"
    return "Low"


def compute_risk_coverage_curve(
    y_meta: np.ndarray,
    gatekeeper_risk: np.ndarray,
    naive_strength: np.ndarray,
    discard_rates: tuple[float, ...] = DISCARD_RATES,
) -> pd.DataFrame:
    """Compare remaining accuracy vs discard rate for Gatekeeper vs naive strength filter.

    `y_meta == 1` denotes a failed prediction (incorrect pick), `y_meta == 0` denotes accuracy.
    `gatekeeper_risk` discards highest failure risk first.
    `naive_strength` discards lowest absolute strength (e.g. `abs(pick_elo_diff)`) first.
    """
    n = len(y_meta)
    if n == 0:
        raise ValueError("Empty evaluation array.")

    gk_order = np.argsort(gatekeeper_risk)  # ascending risk -> keep lowest risk
    naive_order = np.argsort(-naive_strength)  # descending strength -> keep strongest edge

    rows: list[dict[str, float]] = []
    for discard in discard_rates:
        keep_count = max(1, int(round(n * (1.0 - discard))))
        gk_keep = gk_order[:keep_count]
        nv_keep = naive_order[:keep_count]

        gk_acc = float(1.0 - np.mean(y_meta[gk_keep]))
        nv_acc = float(1.0 - np.mean(y_meta[nv_keep]))
        rows.append(
            {
                "discard_rate": float(discard),
                "coverage": float(keep_count / n),
                "n_kept": float(keep_count),
                "gatekeeper_accuracy": gk_acc,
                "naive_accuracy": nv_acc,
                "accuracy_lift": gk_acc - nv_acc,
            }
        )
    return pd.DataFrame(rows)


class GatekeeperArtifact:
    """Self-contained Gatekeeper artifact holding LightGBM, calibrator, bootstrap, and SHAP."""

    def __init__(
        self,
        base_model: Any,
        calibrator: Any,
        bootstrap_models: list[Any],
        thresholds: GatekeeperThresholds,
        feature_names: list[str] | None = None,
    ) -> None:
        self.base_model = base_model
        self.calibrator = calibrator
        self.bootstrap_models = bootstrap_models
        self.thresholds = thresholds
        self.feature_names = feature_names or list(META_FEATURE_COLUMNS)
        self._explainer: shap.TreeExplainer | None = None

    @property
    def explainer(self) -> shap.TreeExplainer:
        """Lazily construct and cache SHAP TreeExplainer on the base LightGBM model."""
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.base_model)
        return self._explainer

    def _prepare_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[self.feature_names].copy()
        for col in self.feature_names:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
        return out

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        """Return uncalibrated base LightGBM failure probabilities."""
        x = self._prepare_frame(df)
        return self.base_model.predict_proba(x)[:, 1]

    def predict_calibrated(self, df: pd.DataFrame) -> np.ndarray:
        """Return isotonic-calibrated failure risk probabilities in [0, 1]."""
        x = self._prepare_frame(df)
        if hasattr(self.calibrator, "predict_proba"):
            calibrated = self.calibrator.predict_proba(x)[:, 1]
        else:
            raw = self.base_model.predict_proba(x)[:, 1]
            calibrated = self.calibrator.predict(raw)
        return np.clip(np.asarray(calibrated, dtype=float), 0.0, 1.0)

    def predict_uncertainty(self, df: pd.DataFrame) -> np.ndarray:
        """Return bootstrap ensemble standard deviation for each row."""
        x = self._prepare_frame(df)
        boot_preds = np.column_stack([m.predict_proba(x)[:, 1] for m in self.bootstrap_models])
        return np.std(boot_preds, axis=1)

    def explain_shap(self, df: pd.DataFrame) -> np.ndarray:
        """Return SHAP values array of shape (n_rows, n_features) for class 1 (failure)."""
        x = self._prepare_frame(df)
        shap_vals = self.explainer.shap_values(x)
        if isinstance(shap_vals, list):
            # Older binary SHAP returns [class0, class1]
            arr = np.asarray(shap_vals[1], dtype=float)
        else:
            arr = np.asarray(shap_vals, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 1]
        return arr

    def predict_with_details(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        """Run full inference: calibrated risk score, uncertainty band, decision, and SHAP."""
        risk_scores = self.predict_calibrated(df)
        uncertainties = self.predict_uncertainty(df)
        shap_matrix = self.explain_shap(df)

        results: list[dict[str, Any]] = []
        for idx in range(len(df)):
            risk = float(risk_scores[idx])
            std = float(uncertainties[idx])
            row_shap = {
                feat: float(shap_matrix[idx, j])
                for j, feat in enumerate(self.feature_names)
            }
            results.append(
                {
                    "failure_risk_score": risk,
                    "uncertainty_std": std,
                    "confidence_band": assign_confidence_band(std, self.thresholds),
                    "decision": assign_decision(risk, self.thresholds),
                    "shap_values": row_shap,
                }
            )
        return results


class GatekeeperPyFunc(mlflow.pyfunc.PythonModel):
    """MLflow PyFunc wrapper exposing the GatekeeperArtifact."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        self.artifact: GatekeeperArtifact = joblib.load(context.artifacts["gatekeeper_bundle"])

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        details = self.artifact.predict_with_details(model_input)
        return pd.DataFrame(
            [
                {
                    "failure_risk_score": d["failure_risk_score"],
                    "uncertainty_std": d["uncertainty_std"],
                    "confidence_band": d["confidence_band"],
                    "decision": d["decision"],
                }
                for d in details
            ]
        )
