"""Walk-forward training of Model 1 (calibrated Logistic Regression) and MLflow registration."""

import logging
from dataclasses import dataclass

import mlflow
import numpy as np
import pandas as pd
import polars as pl
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import settings
from src.features.pick_perspective import MODEL1_FEATURES
from src.ingestion.db import get_engine

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "nba_model1_walk_forward"
MIN_GAMES_FULL_SEASON = 800


@dataclass(frozen=True)
class FoldMetrics:
    """Evaluation summary for a single temporal walk-forward fold."""

    fold: int
    train_seasons: tuple[str, ...]
    val_season: str
    n_train: int
    n_val: int
    accuracy: float
    brier_score: float
    log_loss_val: float
    home_baseline_accuracy: float
    home_baseline_brier: float


def build_model1_estimator() -> CalibratedClassifierCV:
    """Create a temporally calibrated Logistic Regression pipeline for Model 1."""
    base_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
        ]
    )
    return CalibratedClassifierCV(
        estimator=base_pipe,
        method="sigmoid",
        cv=TimeSeriesSplit(n_splits=5),
    )


def prepare_model1_matrix(df: pl.DataFrame) -> pd.DataFrame:
    """Extract numeric feature matrix for Model 1 in deterministic column order."""
    pdf = df.select(MODEL1_FEATURES).to_pandas()
    pdf["home_is_home"] = pdf["home_is_home"].astype(float)
    for col in MODEL1_FEATURES:
        pdf[col] = pdf[col].astype(float)
    return pdf


def select_completed_seasons(df: pl.DataFrame, max_seasons: int = 5) -> list[str]:
    """Return sorted list of up to `max_seasons` completed regular seasons."""
    counts = (
        df.group_by("season")
        .len()
        .filter(pl.col("len") >= MIN_GAMES_FULL_SEASON)
        .sort("season")
    )
    seasons = counts["season"].to_list()
    if len(seasons) < 5:
        raise ValueError(
            f"Expected at least 5 completed seasons (>={MIN_GAMES_FULL_SEASON} games each), "
            f"found {seasons}."
        )
    return seasons[:max_seasons]


def run_walk_forward(
    df: pl.DataFrame,
    seasons: list[str],
) -> tuple[pl.DataFrame, list[FoldMetrics]]:
    """Run expanding walk-forward validation across seasons 3, 4, and 5."""
    oof_frames: list[pl.DataFrame] = []
    metrics_list: list[FoldMetrics] = []

    for fold_idx, val_season in enumerate(seasons[2:], start=1):
        train_seasons = tuple(seasons[: fold_idx + 1])
        train_df = df.filter(pl.col("season").is_in(list(train_seasons))).sort(
            ["game_date", "game_id"]
        )
        val_df = df.filter(pl.col("season") == val_season).sort(["game_date", "game_id"])

        x_train = prepare_model1_matrix(train_df)
        y_train = train_df["home_win"].cast(pl.Int8).to_numpy()
        x_val = prepare_model1_matrix(val_df)
        y_val = val_df["home_win"].cast(pl.Int8).to_numpy()

        model = build_model1_estimator()
        model.fit(x_train, y_train)
        probs = model.predict_proba(x_val)[:, 1]
        preds = (probs >= 0.5).astype(int)

        home_prior = float(np.mean(y_train))
        baseline_probs = np.full(len(y_val), home_prior)
        baseline_preds = np.ones(len(y_val), dtype=int)

        fm = FoldMetrics(
            fold=fold_idx,
            train_seasons=train_seasons,
            val_season=val_season,
            n_train=len(train_df),
            n_val=len(val_df),
            accuracy=float(accuracy_score(y_val, preds)),
            brier_score=float(brier_score_loss(y_val, probs)),
            log_loss_val=float(log_loss(y_val, probs)),
            home_baseline_accuracy=float(accuracy_score(y_val, baseline_preds)),
            home_baseline_brier=float(brier_score_loss(y_val, baseline_probs)),
        )
        metrics_list.append(fm)

        oof_frames.append(
            val_df.select(["game_id", "season", "game_date", "home_win"]).with_columns(
                pl.lit(fold_idx).alias("fold"),
                pl.Series("prob_home_win", probs.tolist()),
            )
        )
        logger.info(
            "Fold %d (%s -> %s): acc=%.4f (home_heur=%.4f), brier=%.4f (heur=%.4f), logloss=%.4f",
            fm.fold,
            "+".join(fm.train_seasons),
            fm.val_season,
            fm.accuracy,
            fm.home_baseline_accuracy,
            fm.brier_score,
            fm.home_baseline_brier,
            fm.log_loss_val,
        )

    return pl.concat(oof_frames), metrics_list


def persist_oof_predictions(engine: Engine, oof_df: pl.DataFrame) -> int:
    """Atomically store walk-forward out-of-fold predictions in gold.model1_oof_predictions."""
    ddl = """
    CREATE TABLE IF NOT EXISTS gold.model1_oof_predictions (
        game_id VARCHAR(16) PRIMARY KEY,
        season VARCHAR(10) NOT NULL,
        game_date DATE NOT NULL,
        home_win BOOLEAN NOT NULL,
        fold INTEGER NOT NULL,
        prob_home_win DOUBLE PRECISION NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_gold_m1_oof_season
        ON gold.model1_oof_predictions (season, game_date);
    """
    rows = oof_df.to_dicts()
    insert_sql = text(
        """
        INSERT INTO gold.model1_oof_predictions (
            game_id, season, game_date, home_win, fold, prob_home_win
        ) VALUES (
            :game_id, :season, :game_date, :home_win, :fold, :prob_home_win
        )
        """
    )
    with engine.begin() as conn:
        for stmt in ddl.split(";"):
            cleaned = stmt.strip()
            if cleaned:
                conn.execute(text(cleaned))
        conn.execute(text("TRUNCATE TABLE gold.model1_oof_predictions"))
        for idx in range(0, len(rows), 1000):
            conn.execute(insert_sql, rows[idx : idx + 1000])
    return len(rows)


def train_and_register_model1(engine: Engine | None = None) -> dict[str, object]:
    """Train walk-forward Model 1, log fold metrics to MLflow, and register final model."""
    db_engine = engine or get_engine()
    query = """
    SELECT
        game_id,
        season,
        game_date,
        home_win,
        elo_diff,
        home_is_home,
        net_rating_l10_diff,
        days_rest_diff
    FROM gold.matchup_features
    WHERE NOT is_scheduled
      AND home_win IS NOT NULL
    ORDER BY game_date ASC, game_id ASC
    """
    with db_engine.connect() as conn:
        df = pl.read_database(query=query, connection=conn)

    seasons = select_completed_seasons(df, max_seasons=5)
    df_5seasons = df.filter(pl.col("season").is_in(seasons)).sort(["game_date", "game_id"])

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    oof_df, fold_metrics = run_walk_forward(df_5seasons, seasons)
    n_oof = persist_oof_predictions(db_engine, oof_df)
    logger.info("Persisted %d out-of-fold predictions to gold.model1_oof_predictions.", n_oof)

    # Fit final production Model 1 on all 5 completed seasons
    x_full = prepare_model1_matrix(df_5seasons)
    y_full = df_5seasons["home_win"].cast(pl.Int8).to_numpy()
    final_model = build_model1_estimator()
    final_model.fit(x_full, y_full)
    full_probs = final_model.predict_proba(x_full)[:, 1]
    signature = infer_signature(x_full, full_probs)

    avg_acc = float(np.mean([m.accuracy for m in fold_metrics]))
    avg_brier = float(np.mean([m.brier_score for m in fold_metrics]))
    avg_logloss = float(np.mean([m.log_loss_val for m in fold_metrics]))

    with mlflow.start_run(run_name="model1_walk_forward_and_final") as run:
        mlflow.log_param("features", ",".join(MODEL1_FEATURES))
        mlflow.log_param("seasons", ",".join(seasons))
        mlflow.log_param("n_games_full", len(df_5seasons))
        mlflow.log_param("n_oof_games", n_oof)

        for fm in fold_metrics:
            mlflow.log_metric(f"fold{fm.fold}_accuracy", fm.accuracy)
            mlflow.log_metric(f"fold{fm.fold}_brier", fm.brier_score)
            mlflow.log_metric(f"fold{fm.fold}_log_loss", fm.log_loss_val)
            mlflow.log_metric(f"fold{fm.fold}_home_baseline_accuracy", fm.home_baseline_accuracy)
            mlflow.log_metric(f"fold{fm.fold}_home_baseline_brier", fm.home_baseline_brier)

        mlflow.log_metric("oof_mean_accuracy", avg_acc)
        mlflow.log_metric("oof_mean_brier", avg_brier)
        mlflow.log_metric("oof_mean_log_loss", avg_logloss)

        model_info = mlflow.sklearn.log_model(
            sk_model=final_model,
            artifact_path="model",
            signature=signature,
            registered_model_name=settings.mlflow_base_model_name,
        )

    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    client.set_registered_model_alias(
        name=settings.mlflow_base_model_name,
        alias="production",
        version=model_info.registered_model_version,
    )

    logger.info(
        "Registered %s version %s (alias='production'). OOF mean acc=%.4f, brier=%.4f",
        settings.mlflow_base_model_name,
        model_info.registered_model_version,
        avg_acc,
        avg_brier,
    )
    return {
        "run_id": run.info.run_id,
        "model_version": model_info.registered_model_version,
        "n_oof": n_oof,
        "oof_mean_accuracy": avg_acc,
        "oof_mean_brier": avg_brier,
        "oof_mean_log_loss": avg_logloss,
        "folds": fold_metrics,
    }


def main() -> None:
    train_and_register_model1()


if __name__ == "__main__":
    main()
