from __future__ import annotations

import json

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nflprediction.evaluation.backtest import run_walk_forward_backtest
from nflprediction.paths import project_paths


def _write_training_games(root, frame: pd.DataFrame) -> None:
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(processed / "training_games.parquet", index=False)


def _weekly_training_frame() -> pd.DataFrame:
    rows = []
    for season in (2019, 2020):
        for week in (1, 2, 3):
            for game_index in (0, 1):
                strength = float((week * 2) + game_index)
                rows.append(
                    {
                        "game_id": f"{season}_{week}_{game_index}",
                        "season": season,
                        "week": week,
                        "game_date": pd.Timestamp(f"{season}-09-{(week * 2) + game_index:02d}"),
                        "home_team": "AAA",
                        "away_team": "BBB",
                        "rating_diff": strength if game_index == 1 else -strength,
                        "rest_diff": float(week - game_index),
                        "home_win": int(game_index == 1),
                    }
                )
    return pd.DataFrame(rows)


def test_walk_forward_backtest_is_deterministic_for_same_input_and_config(tmp_path) -> None:
    _write_training_games(tmp_path, _weekly_training_frame())
    paths = project_paths(tmp_path)

    first_report = run_walk_forward_backtest(
        paths=paths,
        model_name="logistic",
        start_season=2020,
        end_season=2020,
    )
    second_report = run_walk_forward_backtest(
        paths=paths,
        model_name="logistic",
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
        "game_id",
        "season",
        "week",
        "validation_season",
        "validation_week",
        "training_start_season",
        "training_end_season",
        "training_game_count",
        "predicted_home_win_probability",
        "actual_home_win",
    }
    assert expected_prediction_columns.issubset(first_predictions.columns)

    metrics = json.loads((first_report / "metrics.json").read_text())
    assert metrics["mode"] == "weekly_walk_forward"
    assert metrics["prediction_count"] == len(first_predictions)
    assert "by_season" in metrics
    assert "by_season_week" in metrics


def test_walk_forward_week_one_trains_only_on_prior_seasons(tmp_path) -> None:
    frame = _weekly_training_frame()
    _write_training_games(tmp_path, frame)

    report = run_walk_forward_backtest(
        paths=project_paths(tmp_path),
        model_name="logistic",
        start_season=2020,
        end_season=2020,
    )

    predictions = pd.read_parquet(report / "predictions.parquet")
    week_one_predictions = predictions.loc[
        (predictions["validation_season"] == 2020)
        & (predictions["validation_week"] == 1)
    ]

    prior_season_count = len(frame.loc[frame["season"] < 2020])
    assert week_one_predictions["training_start_season"].unique().tolist() == [2019]
    assert week_one_predictions["training_end_season"].unique().tolist() == [2019]
    assert week_one_predictions["training_game_count"].unique().tolist() == [
        prior_season_count
    ]


def test_walk_forward_later_weeks_include_earlier_same_season_games(tmp_path) -> None:
    frame = _weekly_training_frame()
    _write_training_games(tmp_path, frame)

    report = run_walk_forward_backtest(
        paths=project_paths(tmp_path),
        model_name="logistic",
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
    assert week_three_predictions["training_start_season"].unique().tolist() == [2019]
    assert week_three_predictions["training_end_season"].unique().tolist() == [2020]
    assert week_three_predictions["training_game_count"].unique().tolist() == [
        expected_training_count
    ]


def test_walk_forward_backtest_betting_columns_raise_validation_error(tmp_path) -> None:
    frame = _weekly_training_frame()
    frame["home_moneyline"] = -140
    _write_training_games(tmp_path, frame)

    with pytest.raises(ValueError, match="Betting/odds columns"):
        run_walk_forward_backtest(
            paths=project_paths(tmp_path),
            model_name="logistic",
            start_season=2020,
            end_season=2020,
        )
