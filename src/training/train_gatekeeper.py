"""Train Model 2 (LightGBM risk filter), isotonic calibration, bootstrap ensemble, and SHAP."""

import logging
import tempfile
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import mlflow
import numpy as np
import pandas as pd
import polars as pl
import shap
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold

from src.config import settings
from src.features.pick_perspective import META_FEATURE_COLUMNS
from src.ingestion.db import get_engine
from src.training.gatekeeper_bundle import (
    GatekeeperArtifact,
    GatekeeperPyFunc,
    GatekeeperThresholds,
    compute_risk_coverage_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "nba_model2_gatekeeper"
N_BOOTSTRAP_MODELS = 7


def _build_lgbm(random_state: int) -> lgb.LGBMClassifier:
    """Create a regularized shallow LightGBM classifier suited for noisy sports meta-labels."""
    return lgb.LGBMClassifier(
        n_estimators=140,
        learning_rate=0.03,
        num_leaves=8,
        max_depth=3,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=random_state,
        verbose=-1,
        n_jobs=-1,
    )


def _save_calibration_plot(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    out_path: Path,
) -> None:
    """Save reliability diagram comparing raw vs isotonic-calibrated Model 2."""
    prob_true_raw, prob_pred_raw = calibration_curve(y_true, raw_probs, n_bins=10, strategy="quantile")
    prob_true_cal, prob_pred_cal = calibration_curve(y_true, cal_probs, n_bins=10, strategy="quantile")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.plot(prob_pred_raw, prob_true_raw, marker="o", label="Raw LightGBM")
    ax.plot(prob_pred_cal, prob_true_cal, marker="s", label="Isotonic Calibrated")
    ax.set_xlabel("Predicted Failure Risk")
    ax.set_ylabel("Observed Failure Rate")
    ax.set_title("Model 2 Calibration Curve (Test Season)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _save_risk_coverage_plot(rc_df: pd.DataFrame, out_path: Path) -> None:
    """Save Risk-Coverage curve comparing Gatekeeper vs naive Elo filter."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        rc_df["discard_rate"] * 100,
        rc_df["gatekeeper_accuracy"] * 100,
        marker="o",
        linewidth=2,
        label="Gatekeeper (Model 2)",
    )
    ax.plot(
        rc_df["discard_rate"] * 100,
        rc_df["naive_accuracy"] * 100,
        marker="x",
        linestyle="--",
        linewidth=2,
        label="Naive Elo-Diff Filter",
    )
    ax.set_xlabel("Discarded Games (%)")
    ax.set_ylabel("Remaining Pick Accuracy (%)")
    ax.set_title("Risk-Coverage Curve on Intact Test Season")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _save_shap_summary_plot(
    shap_values: np.ndarray,
    x_test: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save SHAP global bar summary plot for Model 2."""
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, x_test, plot_type="bar", max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def train_gatekeeper_from_df(meta_df: pl.DataFrame) -> dict[str, object]:
    """Train, calibrate, evaluate, and return GatekeeperArtifact + evaluation artifacts."""
    seasons = sorted(meta_df["season"].unique().to_list())
    if len(seasons) < 3:
        raise ValueError(f"Expected at least 3 OOF seasons in meta dataset, found {seasons}.")

    train_cal_seasons = seasons[:-1]
    test_season = seasons[-1]

    train_cal_df = (
        meta_df.filter(pl.col("season").is_in(train_cal_seasons))
        .sort(["game_date", "game_id", "picked_team_id"])
    )
    test_df = (
        meta_df.filter(pl.col("season") == test_season)
        .sort(["game_date", "game_id", "picked_team_id"])
    )

    x_train_cal = train_cal_df.select(META_FEATURE_COLUMNS).to_pandas().astype(float)
    y_train_cal = train_cal_df["y_meta"].to_numpy()
    x_test = test_df.select(META_FEATURE_COLUMNS).to_pandas().astype(float)
    y_test = test_df["y_meta"].to_numpy()

    # 1. CalibratedClassifierCV with 5 sequential blocks + isotonic calibration (bagged across folds)
    kf = KFold(n_splits=5, shuffle=False)
    calibrator = CalibratedClassifierCV(
        estimator=_build_lgbm(random_state=42),
        method="isotonic",
        cv=kf,
    )
    calibrator.fit(x_train_cal, y_train_cal)

    # 2. Train uncalibrated base LightGBM classifier on Seasons 3-4 (for raw comparison & TreeExplainer)
    base_model = _build_lgbm(random_state=42)
    base_model.fit(x_train_cal, y_train_cal)

    # 3. Bootstrap ensemble for uncertainty quantification
    rng = np.random.default_rng(42)
    bootstrap_models: list[lgb.LGBMClassifier] = []
    n_train_cal = len(x_train_cal)
    for b_idx in range(N_BOOTSTRAP_MODELS):
        sample_idx = rng.integers(0, n_train_cal, size=n_train_cal)
        m_boot = _build_lgbm(random_state=100 + b_idx)
        m_boot.fit(x_train_cal.iloc[sample_idx], y_train_cal[sample_idx])
        bootstrap_models.append(m_boot)

    # Derive uncertainty band thresholds from train-cal bootstrap std quantiles
    cal_boot_preds = np.column_stack(
        [m.predict_proba(x_train_cal)[:, 1] for m in bootstrap_models]
    )
    cal_stds = np.std(cal_boot_preds, axis=1)
    q33, q66 = np.quantile(cal_stds, [0.33, 0.66])

    # Derive decision thresholds on calibrated favorite picks:
    # APPROVE lowest-risk ~60%, CAUTION middle ~20%, REJECT highest-risk ~20%
    cal_fav_mask = train_cal_df["is_model1_favorite"].to_numpy()
    cal_fav_risk = calibrator.predict_proba(x_train_cal.loc[cal_fav_mask])[:, 1]
    caution_thr = float(np.quantile(cal_fav_risk, 0.60))
    reject_thr = float(np.quantile(cal_fav_risk, 0.80))
    if reject_thr <= caution_thr:
        reject_thr = min(0.95, caution_thr + 0.05)

    thresholds = GatekeeperThresholds(
        caution_risk_threshold=round(caution_thr, 4),
        reject_risk_threshold=round(reject_thr, 4),
        uncertainty_high_max=round(float(q33), 6),
        uncertainty_medium_max=round(float(q66), 6),
    )

    artifact = GatekeeperArtifact(
        base_model=base_model,
        calibrator=calibrator,
        bootstrap_models=bootstrap_models,
        thresholds=thresholds,
        feature_names=META_FEATURE_COLUMNS,
    )

    # Evaluate on intact Test Season (Season 5)
    raw_test_all = artifact.predict_raw(x_test)
    cal_test_all = artifact.predict_calibrated(x_test)
    brier_raw_all = float(brier_score_loss(y_test, raw_test_all))
    brier_cal_all = float(brier_score_loss(y_test, cal_test_all))
    roc_auc_all = float(roc_auc_score(y_test, cal_test_all))

    # Risk-Coverage on Model 1's actual favorite picks in Test Season
    fav_mask = test_df["is_model1_favorite"].to_numpy()
    x_test_fav = x_test.loc[fav_mask].reset_index(drop=True)
    y_test_fav = y_test[fav_mask]
    raw_test_fav = artifact.predict_raw(x_test_fav)
    cal_test_fav = artifact.predict_calibrated(x_test_fav)
    brier_raw_fav = float(brier_score_loss(y_test_fav, raw_test_fav))
    brier_cal_fav = float(brier_score_loss(y_test_fav, cal_test_fav))

    naive_strength = np.abs(x_test_fav["pick_elo_diff"].to_numpy())
    rc_df = compute_risk_coverage_curve(
        y_meta=y_test_fav,
        gatekeeper_risk=cal_test_fav,
        naive_strength=naive_strength,
    )

    # Validate SHAP values on test favorites
    shap_vals_fav = artifact.explain_shap(x_test_fav)
    mean_abs_shap = np.mean(np.abs(shap_vals_fav), axis=0)
    top_shap_features = sorted(
        zip(META_FEATURE_COLUMNS, mean_abs_shap.tolist(), strict=True),
        key=lambda item: item[1],
        reverse=True,
    )[:10]

    logger.info(
        "Test %s | Brier all: raw=%.4f -> cal=%.4f | Brier fav: raw=%.4f -> cal=%.4f | AUC=%.4f",
        test_season,
        brier_raw_all,
        brier_cal_all,
        brier_raw_fav,
        brier_cal_fav,
        roc_auc_all,
    )
    logger.info("Risk-Coverage on %s Model-1 Favorites:\n%s", test_season, rc_df.to_string(index=False))
    logger.info("Top 10 SHAP features: %s", [(k, round(v, 4)) for k, v in top_shap_features])

    return {
        "artifact": artifact,
        "train_cal_seasons": train_cal_seasons,
        "test_season": test_season,
        "x_test_fav": x_test_fav,
        "y_test_fav": y_test_fav,
        "raw_test_fav": raw_test_fav,
        "cal_test_fav": cal_test_fav,
        "shap_vals_fav": shap_vals_fav,
        "rc_df": rc_df,
        "metrics": {
            "brier_raw_all": brier_raw_all,
            "brier_cal_all": brier_cal_all,
            "brier_raw_fav": brier_raw_fav,
            "brier_cal_fav": brier_cal_fav,
            "roc_auc_all": roc_auc_all,
            "caution_risk_threshold": thresholds.caution_risk_threshold,
            "reject_risk_threshold": thresholds.reject_risk_threshold,
        },
        "top_shap_features": top_shap_features,
    }


def train_and_register_gatekeeper() -> dict[str, object]:
    """Load gold.meta_training_dataset, train Model 2, and register in MLflow."""
    engine = get_engine()
    query = """
    SELECT *
    FROM gold.meta_training_dataset
    ORDER BY game_date ASC, game_id ASC, picked_team_id ASC
    """
    with engine.connect() as conn:
        meta_df = pl.read_database(query=query, connection=conn)

    if meta_df.is_empty():
        raise RuntimeError(
            "gold.meta_training_dataset is empty. Run Phase 4 (`build_meta_dataset`) first."
        )

    res = train_gatekeeper_from_df(meta_df)
    artifact: GatekeeperArtifact = res["artifact"]  # type: ignore[assignment]
    rc_df: pd.DataFrame = res["rc_df"]  # type: ignore[assignment]
    metrics: dict[str, float] = res["metrics"]  # type: ignore[assignment]

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        bundle_path = tmp_path / "gatekeeper_bundle.joblib"
        cal_plot_path = tmp_path / "calibration_curve.png"
        rc_plot_path = tmp_path / "risk_coverage_curve.png"
        shap_plot_path = tmp_path / "shap_summary.png"
        rc_csv_path = tmp_path / "risk_coverage.csv"

        joblib.dump(artifact, bundle_path)
        _save_calibration_plot(
            res["y_test_fav"],  # type: ignore[arg-type]
            res["raw_test_fav"],  # type: ignore[arg-type]
            res["cal_test_fav"],  # type: ignore[arg-type]
            cal_plot_path,
        )
        _save_risk_coverage_plot(rc_df, rc_plot_path)
        _save_shap_summary_plot(
            res["shap_vals_fav"],  # type: ignore[arg-type]
            res["x_test_fav"],  # type: ignore[arg-type]
            shap_plot_path,
        )
        rc_df.to_csv(rc_csv_path, index=False)

        sample_input = res["x_test_fav"].head(5)  # type: ignore[union-attr]
        sample_details = artifact.predict_with_details(sample_input)
        sample_output = pd.DataFrame(
            [
                {
                    "failure_risk_score": d["failure_risk_score"],
                    "uncertainty_std": d["uncertainty_std"],
                    "confidence_band": d["confidence_band"],
                    "decision": d["decision"],
                }
                for d in sample_details
            ]
        )
        signature = infer_signature(sample_input, sample_output)

        with mlflow.start_run(run_name="model2_lightgbm_calibrated_shap") as run:
            mlflow.log_param("train_cal_seasons", ",".join(res["train_cal_seasons"]))  # type: ignore[arg-type]
            mlflow.log_param("test_season", res["test_season"])
            mlflow.log_param("n_bootstrap_models", N_BOOTSTRAP_MODELS)
            mlflow.log_param("n_features", len(META_FEATURE_COLUMNS))

            for k, v in metrics.items():
                mlflow.log_metric(k, v)
            for _, row in rc_df.iterrows():
                pct = int(round(row["discard_rate"] * 100))
                mlflow.log_metric(f"gk_acc_discard_{pct}", float(row["gatekeeper_accuracy"]))
                mlflow.log_metric(f"naive_acc_discard_{pct}", float(row["naive_accuracy"]))

            mlflow.log_artifact(str(cal_plot_path), artifact_path="evaluation")
            mlflow.log_artifact(str(rc_plot_path), artifact_path="evaluation")
            mlflow.log_artifact(str(shap_plot_path), artifact_path="evaluation")
            mlflow.log_artifact(str(rc_csv_path), artifact_path="evaluation")

            model_info = mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=GatekeeperPyFunc(),
                artifacts={"gatekeeper_bundle": str(bundle_path)},
                signature=signature,
                registered_model_name=settings.mlflow_gatekeeper_model_name,
            )

    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    client.set_registered_model_alias(
        name=settings.mlflow_gatekeeper_model_name,
        alias="production",
        version=model_info.registered_model_version,
    )

    logger.info(
        "Registered %s version %s (alias='production').",
        settings.mlflow_gatekeeper_model_name,
        model_info.registered_model_version,
    )
    res["run_id"] = run.info.run_id
    res["model_version"] = model_info.registered_model_version
    return res


def main() -> None:
    train_and_register_gatekeeper()


if __name__ == "__main__":
    main()
