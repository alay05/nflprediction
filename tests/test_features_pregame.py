from __future__ import annotations

import pandas as pd

from nflprediction.features.pregame import build_training_games
from nflprediction.paths import ProjectPaths


def _paths(tmp_path) -> ProjectPaths:
    paths = ProjectPaths(root=tmp_path)
    paths.ensure()
    return paths


def _write_processed(paths: ProjectPaths, games: pd.DataFrame, stats: pd.DataFrame) -> None:
    games.to_parquet(paths.processed / "games.parquet", index=False)
    stats.to_parquet(paths.processed / "team_game_stats.parquet", index=False)


def _base_games() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": "2023_17_A_B",
                "season": 2023,
                "week": 17,
                "game_type": "REG",
                "game_date": "2023-12-24",
                "home_team": "A",
                "away_team": "B",
                "home_score": 24,
                "away_score": 14,
                "closing_line": -3.5,
            },
            {
                "game_id": "2024_01_A_B",
                "season": 2024,
                "week": 1,
                "game_type": "REG",
                "game_date": "2024-09-08",
                "home_team": "A",
                "away_team": "B",
                "home_score": 21,
                "away_score": 17,
                "closing_line": -1.5,
            },
            {
                "game_id": "2024_02_A_B",
                "season": 2024,
                "week": 2,
                "game_type": "REG",
                "game_date": "2024-09-15",
                "home_team": "A",
                "away_team": "B",
                "home_score": 10,
                "away_score": 13,
                "closing_line": 2.0,
            },
            {
                "game_id": "2024_03_A_B",
                "season": 2024,
                "week": 3,
                "game_type": "REG",
                "game_date": "2024-09-22",
                "home_team": "A",
                "away_team": "B",
                "home_score": 20,
                "away_score": 20,
                "closing_line": 0.5,
            },
        ]
    )


def _base_stats() -> pd.DataFrame:
    rows = []
    values = {
        "2023_17_A_B": {"A": 10.0, "B": 4.0},
        "2024_01_A_B": {"A": 30.0, "B": 12.0},
        "2024_02_A_B": {"A": 50.0, "B": 8.0},
        "2024_03_A_B": {"A": 70.0, "B": 6.0},
    }
    games = _base_games().set_index("game_id")
    for game_id, team_values in values.items():
        for team, offensive_epa in team_values.items():
            rows.append(
                {
                    "game_id": game_id,
                    "season": int(games.loc[game_id, "season"]),
                    "week": int(games.loc[game_id, "week"]),
                    "game_type": "REG",
                    "game_date": games.loc[game_id, "game_date"],
                    "team": team,
                    "offensive_epa": offensive_epa,
                    "success_rate": offensive_epa / 100.0,
                    "betting_odds": 123.0,
                }
            )
    return pd.DataFrame(rows)


def test_week_one_uses_prior_season_carryover_and_no_current_future_data(tmp_path) -> None:
    paths = _paths(tmp_path)
    _write_processed(paths, _base_games(), _base_stats())

    output = build_training_games(paths)
    training = pd.read_parquet(output)
    week_one = training.loc[training["game_id"] == "2024_01_A_B"].iloc[0]

    assert week_one["home_win"] == 1
    assert week_one["home_games_played_so_far"] == 0
    assert week_one["away_games_played_so_far"] == 0
    assert week_one["home_offensive_epa_prior_season_final8"] == 10.0
    assert week_one["away_offensive_epa_prior_season_final8"] == 4.0
    assert week_one["home_offensive_epa_roll3"] == 10.0
    assert week_one["away_offensive_epa_roll3"] == 4.0
    assert week_one["home_offensive_epa_roll3"] != 30.0


def test_later_weeks_use_only_previous_games_for_games_played_and_rolling(tmp_path) -> None:
    paths = _paths(tmp_path)
    _write_processed(paths, _base_games(), _base_stats())

    output = build_training_games(paths)
    training = pd.read_parquet(output)
    week_two = training.loc[training["game_id"] == "2024_02_A_B"].iloc[0]

    assert week_two["home_win"] == 0
    assert week_two["home_games_played_so_far"] == 1
    assert week_two["away_games_played_so_far"] == 1
    assert week_two["home_offensive_epa_roll3"] == 20.0
    assert week_two["away_offensive_epa_roll3"] == 8.0
    assert week_two["diff_offensive_epa_roll3"] == 12.0
    assert week_two["home_offensive_epa_roll3"] != 50.0


def test_tied_games_are_excluded_and_betting_columns_are_not_emitted(tmp_path) -> None:
    paths = _paths(tmp_path)
    _write_processed(paths, _base_games(), _base_stats())

    output = build_training_games(paths)
    training = pd.read_parquet(output)

    assert "2024_03_A_B" not in set(training["game_id"])
    assert not any("bet" in column.lower() for column in training.columns)
    assert not any("odds" in column.lower() for column in training.columns)
    assert not any("line" in column.lower() for column in training.columns)
