from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from nflprediction.evaluation.prop_markets import evaluate_receiving_prop_markets
from nflprediction.paths import project_paths


def test_evaluate_receiving_prop_markets_writes_picks_and_grades_results(tmp_path) -> None:
    paths = project_paths(tmp_path)
    paths.ensure()
    predictions_report_dir = _write_predictions_report(paths.reports)
    markets_path = paths.processed / "receiving_prop_markets.parquet"
    _normalized_markets().to_parquet(markets_path, index=False)

    report_dir = evaluate_receiving_prop_markets(
        paths=paths,
        predictions_report=predictions_report_dir,
        markets_path=markets_path,
        edge_threshold=0.0,
    )

    picks_path = report_dir / "picks.parquet"
    metrics_path = report_dir / "metrics.json"
    assert picks_path.exists()
    assert metrics_path.exists()
    assert json.loads(metrics_path.read_text())["selected_bet_count"] == 3

    picks = pd.read_parquet(picks_path)
    selected = picks.loc[picks["selected_bet"]].copy()
    assert len(selected) == 3
    assert set(selected["stat_type"]) == {"receiving_yards", "receptions", "targets"}

    side_column = _first_existing_column(selected, "selected_side", "bet_side", "candidate_side")
    result_column = _first_existing_column(selected, "result", "bet_result", "grade")
    profit_column = _first_existing_column(
        selected,
        "realized_profit_per_unit_staked",
        "profit_per_unit_staked",
        "profit",
    )

    by_stat = selected.set_index("stat_type")
    assert by_stat.loc["receiving_yards", side_column] == "over"
    assert by_stat.loc["receiving_yards", result_column] == "win"
    assert by_stat.loc["receiving_yards", profit_column] == pytest.approx(1.0)

    assert by_stat.loc["receptions", side_column] == "under"
    assert by_stat.loc["receptions", result_column] == "loss"
    assert by_stat.loc["receptions", profit_column] == pytest.approx(-1.0)

    assert by_stat.loc["targets", side_column] == "over"
    assert by_stat.loc["targets", result_column] == "push"
    assert by_stat.loc["targets", profit_column] == pytest.approx(0.0)


def test_evaluate_receiving_prop_markets_matches_by_id_and_name_fallback(
    tmp_path,
) -> None:
    paths = project_paths(tmp_path)
    paths.ensure()
    predictions_report_dir = _write_predictions_report(paths.reports)
    markets_path = paths.processed / "receiving_prop_markets.parquet"
    _normalized_markets().to_parquet(markets_path, index=False)

    report_dir = evaluate_receiving_prop_markets(
        paths=paths,
        predictions_report=predictions_report_dir,
        markets_path=markets_path,
        edge_threshold=0.0,
    )

    picks = pd.read_parquet(report_dir / "picks.parquet")
    joined_players = set(picks.loc[picks["selected_bet"], "prediction_player_name"])
    assert joined_players == {"Alpha Receiver", "Beta Receiver", "Gamma Receiver"}

    name_fallback_pick = picks.loc[picks["stat_type"].eq("receptions")].iloc[0]
    assert pd.isna(name_fallback_pick["player_id"])
    assert name_fallback_pick["prediction_player_id"] == "00-0000002"
    assert name_fallback_pick["actual_stat_value"] == pytest.approx(7.0)


def test_evaluate_receiving_prop_markets_filters_selected_book(tmp_path) -> None:
    paths = project_paths(tmp_path)
    paths.ensure()
    predictions_report_dir = _write_predictions_report(paths.reports)
    markets = pd.concat(
        [
            _normalized_markets(),
            _normalized_markets().assign(sportsbook="fanduel", book="fanduel"),
        ],
        ignore_index=True,
    )
    markets_path = paths.processed / "receiving_prop_markets.parquet"
    markets.to_parquet(markets_path, index=False)

    report_dir = evaluate_receiving_prop_markets(
        paths=paths,
        predictions_report=predictions_report_dir,
        markets_path=markets_path,
        edge_threshold=0.0,
        selected_book="draftkings",
    )

    picks = pd.read_parquet(report_dir / "picks.parquet")
    assert set(picks["book"]) == {"draftkings"}
    assert len(picks) == 3


def test_prop_market_evaluation_does_not_require_market_features(tmp_path) -> None:
    paths = project_paths(tmp_path)
    paths.ensure()
    predictions = _predictions()
    forbidden_fragments = ("odds", "market", "sportsbook", "line", "vig", "book")
    assert not any(
        fragment in column.lower()
        for column in predictions.columns
        for fragment in forbidden_fragments
    )

    predictions_report_dir = _write_predictions_report(paths.reports, predictions)
    markets_path = paths.processed / "receiving_prop_markets.parquet"
    _normalized_markets().to_parquet(markets_path, index=False)

    report_dir = evaluate_receiving_prop_markets(
        paths=paths,
        predictions_report=predictions_report_dir,
        markets_path=markets_path,
        edge_threshold=0.0,
    )

    assert (report_dir / "picks.parquet").exists()


def _write_predictions_report(
    reports_dir: Path,
    predictions: pd.DataFrame | None = None,
) -> Path:
    report_dir = reports_dir / "player_stats" / "fixture_receiving_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (predictions if predictions is not None else _predictions()).to_parquet(
        report_dir / "predictions.parquet",
        index=False,
    )
    (report_dir / "metrics.json").write_text(json.dumps({"prediction_count": 3}) + "\n")
    return report_dir


def _predictions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": "2025_01_ARI_BUF",
                "season": 2025,
                "week": 1,
                "player_id": "00-0000001",
                "player_display_name": "Alpha Receiver",
                "position": "WR",
                "team": "ARI",
                "opponent_team": "BUF",
                "validation_season": 2025,
                "validation_week": 1,
                "model_name": "ridge",
                "model_version": "fixture",
                "training_start_season": 2021,
                "training_end_season": 2024,
                "training_row_count": 400,
                "feature_snapshot_hash": "alpha",
                "predicted_targets": 8.0,
                "predicted_receptions": 6.0,
                "predicted_receiving_yards": 80.0,
                "targets_p10": 6.0,
                "targets_p50": 8.0,
                "targets_p90": 10.0,
                "receptions_p10": 4.5,
                "receptions_p50": 6.0,
                "receptions_p90": 7.5,
                "receiving_yards_p10": 70.0,
                "receiving_yards_p50": 80.0,
                "receiving_yards_p90": 90.0,
                "actual_targets": 8.0,
                "actual_receptions": 6.0,
                "actual_receiving_yards": 60.0,
            },
            {
                "game_id": "2025_01_ARI_BUF",
                "season": 2025,
                "week": 1,
                "player_id": "00-0000002",
                "player_display_name": "Beta Receiver",
                "position": "WR",
                "team": "BUF",
                "opponent_team": "ARI",
                "validation_season": 2025,
                "validation_week": 1,
                "model_name": "ridge",
                "model_version": "fixture",
                "training_start_season": 2021,
                "training_end_season": 2024,
                "training_row_count": 400,
                "feature_snapshot_hash": "beta",
                "predicted_targets": 4.0,
                "predicted_receptions": 2.0,
                "predicted_receiving_yards": 25.0,
                "targets_p10": 2.0,
                "targets_p50": 4.0,
                "targets_p90": 6.0,
                "receptions_p10": 1.0,
                "receptions_p50": 2.0,
                "receptions_p90": 3.0,
                "receiving_yards_p10": 15.0,
                "receiving_yards_p50": 25.0,
                "receiving_yards_p90": 35.0,
                "actual_targets": 9.0,
                "actual_receptions": 7.0,
                "actual_receiving_yards": 70.0,
            },
            {
                "game_id": "2025_01_ARI_BUF",
                "season": 2025,
                "week": 1,
                "player_id": "00-0000003",
                "player_display_name": "Gamma Receiver",
                "position": "TE",
                "team": "ARI",
                "opponent_team": "BUF",
                "validation_season": 2025,
                "validation_week": 1,
                "model_name": "ridge",
                "model_version": "fixture",
                "training_start_season": 2021,
                "training_end_season": 2024,
                "training_row_count": 400,
                "feature_snapshot_hash": "gamma",
                "predicted_targets": 9.0,
                "predicted_receptions": 5.0,
                "predicted_receiving_yards": 55.0,
                "targets_p10": 8.0,
                "targets_p50": 9.0,
                "targets_p90": 10.0,
                "receptions_p10": 4.0,
                "receptions_p50": 5.0,
                "receptions_p90": 6.0,
                "receiving_yards_p10": 45.0,
                "receiving_yards_p50": 55.0,
                "receiving_yards_p90": 65.0,
                "actual_targets": 6.0,
                "actual_receptions": 4.0,
                "actual_receiving_yards": 42.0,
            },
        ]
    )


def _normalized_markets() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "sportsbook": "draftkings",
                "source": "fixture",
                "book": "draftkings",
                "timestamp": "2025-09-07T12:00:00Z",
                "snapshot_timestamp": "2025-09-07T12:00:00Z",
                "commence_time": "2025-09-07T17:00:00Z",
                "season": 2025,
                "week": 1,
                "game_id": "2025_01_ARI_BUF",
                "player_id": "00-0000001",
                "player_name": "Alpha Receiver",
                "team": "ARI",
                "opponent_team": "BUF",
                "stat_type": "receiving_yards",
                "line": 50.0,
                "over_price": +100,
                "under_price": -110,
                "over_no_vig_probability": 0.4883720930232558,
                "under_no_vig_probability": 0.5116279069767442,
            },
            {
                "sportsbook": "draftkings",
                "source": "fixture",
                "book": "draftkings",
                "timestamp": "2025-09-07T12:00:00Z",
                "snapshot_timestamp": "2025-09-07T12:00:00Z",
                "commence_time": "2025-09-07T17:00:00Z",
                "season": 2025,
                "week": 1,
                "game_id": "2025_01_ARI_BUF",
                "player_id": None,
                "player_name": "Beta Receiver",
                "team": "BUF",
                "opponent_team": "ARI",
                "stat_type": "receptions",
                "line": 5.5,
                "over_price": -110,
                "under_price": +100,
                "over_no_vig_probability": 0.5116279069767442,
                "under_no_vig_probability": 0.4883720930232558,
            },
            {
                "sportsbook": "draftkings",
                "source": "fixture",
                "book": "draftkings",
                "timestamp": "2025-09-07T12:00:00Z",
                "snapshot_timestamp": "2025-09-07T12:00:00Z",
                "commence_time": "2025-09-07T17:00:00Z",
                "season": 2025,
                "week": 1,
                "game_id": "2025_01_ARI_BUF",
                "player_id": "00-0000003",
                "player_name": "Gamma Receiver",
                "team": "ARI",
                "opponent_team": "BUF",
                "stat_type": "targets",
                "line": 6.0,
                "over_price": +100,
                "under_price": -110,
                "over_no_vig_probability": 0.4883720930232558,
                "under_no_vig_probability": 0.5116279069767442,
            },
        ]
    )


def _first_existing_column(frame: pd.DataFrame, *candidates: str) -> str:
    for column in candidates:
        if column in frame.columns:
            return column
    raise AssertionError(f"Expected one of these columns: {candidates}")
