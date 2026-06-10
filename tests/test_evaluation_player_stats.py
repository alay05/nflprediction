from __future__ import annotations

import json

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nflprediction.evaluation.player_stats import run_receiving_stats_backtest
from nflprediction.paths import project_paths


def _write_player_receiving_games(root, frame: pd.DataFrame) -> None:
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(processed / "player_receiving_games.parquet", index=False)


def _player_receiving_training_frame() -> pd.DataFrame:
    rows = []
    for season in (2019, 2020):
        for week in (1, 2, 3):
            for player_index, position in enumerate(("WR", "TE", "RB")):
                base = float((week * 3) + player_index)
                rows.append(
                    {
                        "player_id": f"player_{player_index}",
                        "player_display_name": f"Player {player_index}",
                        "team": "AAA" if player_index != 1 else "BBB",
                        "opponent_team": "CCC",
                        "position": position,
                        "game_id": f"{season}_{week}_{player_index}",
                        "season": season,
                        "week": week,
                        "usage_roll3_targets": base + (season - 2019),
                        "usage_roll3_receptions": base / 2.0,
                        "usage_roll3_receiving_yards": base * 8.0,
                        "season_targets_so_far": float(max(week - 1, 0) * 4 + player_index),
                        "team_pass_attempts_roll3": 30.0 + player_index,
                        "targets": int(base + 2),
                        "receptions": int(base),
                        "receiving_yards": int(base * 10),
                    }
                )
    return pd.DataFrame(rows)


def test_receiving_stats_backtest_is_deterministic_for_same_input_and_config(tmp_path) -> None:
    _write_player_receiving_games(tmp_path, _player_receiving_training_frame())
    paths = project_paths(tmp_path)

    first_report = run_receiving_stats_backtest(
        paths=paths,
        model_name="ridge",
        start_season=2020,
        end_season=2020,
    )
    second_report = run_receiving_stats_backtest(
        paths=paths,
        model_name="ridge",
        start_season=2020,
        end_season=2020,
    )

    assert second_report == first_report
    assert (first_report / "predictions.parquet").exists()
    assert (first_report / "metrics.json").exists()

    first_predictions = pd.read_parquet(first_report / "predictions.parquet")
    second_predictions = pd.read_parquet(second_report / "predictions.parquet")
    assert_frame_equal(second_predictions, first_predictions)

    expected_prediction_columns = {
        "player_id",
        "game_id",
        "season",
        "week",
        "validation_season",
        "validation_week",
        "training_start_season",
        "training_end_season",
        "predicted_targets",
        "predicted_receptions",
        "predicted_receiving_yards",
        "actual_targets",
        "actual_receptions",
        "actual_receiving_yards",
    }
    assert expected_prediction_columns.issubset(first_predictions.columns)
    assert _training_count_column(first_predictions) in first_predictions.columns
    for target in ("targets", "receptions", "receiving_yards"):
        for percentile in ("p10", "p50", "p90"):
            assert _band_column(first_predictions, target, percentile) in first_predictions.columns

    metrics = json.loads((first_report / "metrics.json").read_text())
    assert metrics["mode"] in {
        "receiving_stats_weekly_walk_forward",
        "receiving_weekly_walk_forward",
    }
    assert metrics["model_name"] == "ridge"
    assert metrics["prediction_count"] == len(first_predictions)
    assert "by_season" in metrics
    assert "by_season_week" in metrics


def test_receiving_stats_week_one_trains_only_on_prior_seasons(tmp_path) -> None:
    frame = _player_receiving_training_frame()
    _write_player_receiving_games(tmp_path, frame)

    report = run_receiving_stats_backtest(
        paths=project_paths(tmp_path),
        model_name="ridge",
        start_season=2020,
        end_season=2020,
    )

    predictions = pd.read_parquet(report / "predictions.parquet")
    week_one_predictions = predictions.loc[
        (predictions["validation_season"] == 2020)
        & (predictions["validation_week"] == 1)
    ]

    prior_season_count = len(frame.loc[frame["season"] < 2020])
    training_count_column = _training_count_column(predictions)
    assert week_one_predictions["training_start_season"].unique().tolist() == [2019]
    assert week_one_predictions["training_end_season"].unique().tolist() == [2019]
    assert week_one_predictions[training_count_column].unique().tolist() == [
        prior_season_count
    ]
    assert week_one_predictions["validation_season"].unique().tolist() == [2020]
    assert week_one_predictions["validation_week"].unique().tolist() == [1]


def test_receiving_stats_later_weeks_include_earlier_same_season_games(tmp_path) -> None:
    frame = _player_receiving_training_frame()
    _write_player_receiving_games(tmp_path, frame)

    report = run_receiving_stats_backtest(
        paths=project_paths(tmp_path),
        model_name="ridge",
        start_season=2020,
        end_season=2020,
    )

    predictions = pd.read_parquet(report / "predictions.parquet")
    week_three_predictions = predictions.loc[
        (predictions["validation_season"] == 2020)
        & (predictions["validation_week"] == 3)
    ]

    expected_training_count = len(
        frame.loc[(frame["season"] < 2020) | ((frame["season"] == 2020) & (frame["week"] < 3))]
    )
    training_count_column = _training_count_column(predictions)
    assert week_three_predictions["training_start_season"].unique().tolist() == [2019]
    assert week_three_predictions["training_end_season"].unique().tolist() == [2020]
    assert week_three_predictions[training_count_column].unique().tolist() == [
        expected_training_count
    ]
    assert week_three_predictions["validation_season"].unique().tolist() == [2020]
    assert week_three_predictions["validation_week"].unique().tolist() == [3]


def test_receiving_stats_prediction_bands_are_ordered_for_each_target(tmp_path) -> None:
    _write_player_receiving_games(tmp_path, _player_receiving_training_frame())

    report = run_receiving_stats_backtest(
        paths=project_paths(tmp_path),
        model_name="ridge",
        start_season=2020,
        end_season=2020,
    )

    predictions = pd.read_parquet(report / "predictions.parquet")
    for target in ("targets", "receptions", "receiving_yards"):
        p10 = _band_column(predictions, target, "p10")
        p50 = _band_column(predictions, target, "p50")
        p90 = _band_column(predictions, target, "p90")
        assert (predictions[p10] <= predictions[p50]).all()
        assert (predictions[p50] <= predictions[p90]).all()


def test_receiving_stats_backtest_betting_columns_raise_validation_error(tmp_path) -> None:
    frame = _player_receiving_training_frame()
    frame["receiving_yards_odds"] = -110
    _write_player_receiving_games(tmp_path, frame)

    with pytest.raises(ValueError, match="Betting/odds columns"):
        run_receiving_stats_backtest(
            paths=project_paths(tmp_path),
            model_name="ridge",
            start_season=2020,
            end_season=2020,
        )


def _training_count_column(predictions: pd.DataFrame) -> str:
    for column in ("training_game_count", "training_row_count"):
        if column in predictions.columns:
            return column
    raise AssertionError("Predictions are missing training count metadata")


def _band_column(predictions: pd.DataFrame, target: str, percentile: str) -> str:
    for column in (f"predicted_{target}_{percentile}", f"{target}_{percentile}"):
        if column in predictions.columns:
            return column
    raise AssertionError(f"Predictions are missing {percentile} band for {target}")
