"""Unit tests for Model 2 Gatekeeper training, calibration, Risk-Coverage, and SHAP."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.features.pick_perspective import META_FEATURE_COLUMNS
from src.training.gatekeeper_bundle import (
    GatekeeperThresholds,
    assign_confidence_band,
    assign_decision,
    compute_risk_coverage_curve,
)
from src.training.train_gatekeeper import train_gatekeeper_from_df


def test_decision_and_confidence_band_helpers() -> None:
    thr = GatekeeperThresholds(
        caution_risk_threshold=0.35,
        reject_risk_threshold=0.45,
        uncertainty_high_max=0.02,
        uncertainty_medium_max=0.05,
    )
    assert assign_decision(0.20, thr) == "APPROVED"
    assert assign_decision(0.38, thr) == "CAUTION"
    assert assign_decision(0.50, thr) == "REJECTED"

    assert assign_confidence_band(0.01, thr) == "High"
    assert assign_confidence_band(0.03, thr) == "Medium"
    assert assign_confidence_band(0.08, thr) == "Low"


def test_risk_coverage_curve_ordering() -> None:
    y_meta = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])
    gk_risk = np.array([0.1, 0.2, 0.25, 0.3, 0.9, 0.85, 0.8, 0.75, 0.4, 0.7])
    naive_strength = np.array([50, 40, 30, 20, 60, 10, 5, 15, 25, 35])

    rc = compute_risk_coverage_curve(y_meta, gk_risk, naive_strength, discard_rates=(0.0, 0.5))
    assert rc.loc[0, "gatekeeper_accuracy"] == pytest.approx(0.5)
    assert rc.loc[1, "gatekeeper_accuracy"] == pytest.approx(1.0)
    assert rc.loc[1, "gatekeeper_accuracy"] > rc.loc[1, "naive_accuracy"]


def test_train_gatekeeper_synthetic_pipeline_and_shap() -> None:
    rng = np.random.default_rng(123)
    seasons = ["2023-24", "2024-25", "2025-26"]
    rows = []
    start = date(2023, 10, 24)
    game_idx = 0

    for s_idx, season in enumerate(seasons):
        for g in range(300):
            elo_diff = float(rng.normal(0, 120))
            prob = float(1.0 / (1.0 + np.exp(-0.006 * elo_diff)))
            is_b2b = int(rng.random() < 0.25)
            missing = float(rng.uniform(0.0, 4.0))
            three_over = float(rng.normal(0.0, 0.04))

            # True failure risk increases with b2b, missing impact, and 3P mirage
            fail_logit = (
                -0.8
                - 0.004 * elo_diff
                + 0.7 * is_b2b
                + 0.35 * missing
                + 5.0 * max(three_over, 0.0)
            )
            fail_prob = 1.0 / (1.0 + np.exp(-fail_logit))
            y_meta = int(rng.random() < fail_prob)

            row: dict[str, object] = {
                "game_id": f"G{game_idx:05d}",
                "season": season,
                "game_date": start + timedelta(days=s_idx * 365 + (g // 3)),
                "picked_team_id": 1,
                "picked_team": "BOS",
                "opponent_team_id": 2,
                "opponent_team": "MIA",
                "is_model1_favorite": True,
                "y_meta": y_meta,
            }
            for col in META_FEATURE_COLUMNS:
                row[col] = 0.0
            row["model1_prob_for_pick"] = prob
            row["model1_confidence"] = abs(prob - 0.5)
            row["pick_elo_diff"] = elo_diff
            row["pick_is_back_to_back"] = is_b2b
            row["pick_missing_impact"] = missing
            row["pick_3p_overperformance"] = three_over
            rows.append(row)
            game_idx += 1

    meta_df = pl.DataFrame(rows)
    res = train_gatekeeper_from_df(meta_df)
    artifact = res["artifact"]
    x_sample = res["x_test_fav"].head(3)  # type: ignore[union-attr]
    details = artifact.predict_with_details(x_sample)  # type: ignore[attr-defined]

    assert len(details) == 3
    for item in details:
        assert 0.0 <= item["failure_risk_score"] <= 1.0
        assert item["confidence_band"] in {"High", "Medium", "Low"}
        assert item["decision"] in {"APPROVED", "CAUTION", "REJECTED"}
        assert len(item["shap_values"]) == len(META_FEATURE_COLUMNS)
