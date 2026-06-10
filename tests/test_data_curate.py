from __future__ import annotations

import pandas as pd
import pytest

from nflprediction.data.curate import build_curated_tables
from nflprediction.paths import ProjectPaths


def _roster_row(season: int, team: str, player_id: str, position: str) -> dict[str, object]:
    return {
        "season": season,
        "week": 1,
        "game_type": "REG",
        "team": team,
        "gsis_id": player_id,
        "position": position,
    }


def _passing_row(
    season: int,
    week: int,
    team: str,
    player_id: str,
    attempts: int,
) -> dict[str, object]:
    return {
        "season": season,
        "week": week,
        "season_type": "REG",
        "team": team,
        "player_id": player_id,
        "position": "QB",
        "attempts": attempts,
    }


def test_build_curated_tables_from_tiny_raw_files(tmp_path) -> None:
    paths = ProjectPaths(tmp_path)
    paths.ensure()
    pd.DataFrame(
        {
            "game_id": ["2024_01_BAL_KC"],
            "season": [2024],
            "week": [1],
            "game_type": ["REG"],
            "gameday": ["2024-09-05"],
            "home_team": ["KC"],
            "away_team": ["BAL"],
            "home_score": [27],
            "away_score": [20],
            "spread_line": [-3.0],
        }
    ).to_parquet(paths.raw / "schedules.parquet", index=False)
    pd.DataFrame(
        {
            "game_id": ["2024_01_BAL_KC", "2024_01_BAL_KC", "2024_01_BAL_KC"],
            "posteam": ["KC", "BAL", "BAL"],
            "yards_gained": [12, 8, 5],
            "epa": [1.2, -0.5, 0.3],
            "success": [1, 0, 1],
            "pass_attempt": [1, 1, 0],
            "rush_attempt": [0, 0, 1],
            "sack": [0, 1, 0],
            "turnover": [0, 1, 0],
        }
    ).to_parquet(paths.raw / "pbp.parquet", index=False)

    outputs = build_curated_tables(paths)

    games = pd.read_parquet(outputs["games"])
    team_game_stats = pd.read_parquet(outputs["team_game_stats"])

    assert list(games.columns) == [
        "game_id",
        "season",
        "week",
        "game_type",
        "game_date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
    ]
    assert "spread_line" not in games.columns
    assert len(team_game_stats) == 2
    stats_by_team = team_game_stats.set_index("team").to_dict("index")
    assert stats_by_team["KC"]["total_yards"] == 12
    assert stats_by_team["BAL"]["total_yards"] == 13
    assert stats_by_team["BAL"]["turnovers"] == 1
    assert stats_by_team["KC"]["offensive_plays"] == 1
    assert stats_by_team["BAL"]["offensive_plays"] == 2
    assert stats_by_team["KC"]["epa_per_play"] == 1.2
    assert stats_by_team["BAL"]["success_rate"] == 0.5
    assert stats_by_team["BAL"]["pass_rate"] == 0.5
    assert stats_by_team["BAL"]["sacks_allowed"] == 1
    assert stats_by_team["KC"]["scoring_margin"] == 7
    assert stats_by_team["BAL"]["yardage_margin"] == 1


def test_build_curated_tables_adds_time_valid_continuity_features(tmp_path) -> None:
    paths = ProjectPaths(tmp_path)
    paths.ensure()
    pd.DataFrame(
        [
            {
                "game_id": "2023_17_A_B",
                "season": 2023,
                "week": 17,
                "game_type": "REG",
                "gameday": "2023-12-31",
                "home_team": "A",
                "away_team": "B",
                "home_score": 21,
                "away_score": 14,
            },
            {
                "game_id": "2024_01_A_B",
                "season": 2024,
                "week": 1,
                "game_type": "REG",
                "gameday": "2024-09-08",
                "home_team": "A",
                "away_team": "B",
                "home_score": 20,
                "away_score": 17,
            },
            {
                "game_id": "2024_03_A_B",
                "season": 2024,
                "week": 3,
                "game_type": "REG",
                "gameday": "2024-09-22",
                "home_team": "A",
                "away_team": "B",
                "home_score": 24,
                "away_score": 28,
            },
        ]
    ).to_parquet(paths.raw / "schedules.parquet", index=False)
    pd.DataFrame(
        [
            {
                "game_id": game_id,
                "posteam": team,
                "yards_gained": 10,
                "epa": 0.1,
                "success": 1,
                "pass_attempt": 1,
                "rush_attempt": 0,
                "sack": 0,
                "turnover": 0,
            }
            for game_id in ("2023_17_A_B", "2024_01_A_B", "2024_03_A_B")
            for team in ("A", "B")
        ]
    ).to_parquet(paths.raw / "pbp.parquet", index=False)
    pd.DataFrame(
        [
            _roster_row(2023, "A", "qb_a", "QB"),
            _roster_row(2023, "A", "wr_a", "WR"),
            _roster_row(2023, "A", "ol_old", "G"),
            _roster_row(2024, "A", "qb_a", "QB"),
            _roster_row(2024, "A", "wr_a", "WR"),
            _roster_row(2024, "A", "ol_new", "G"),
            _roster_row(2023, "B", "qb_b_old", "QB"),
            _roster_row(2024, "B", "qb_b_new", "QB"),
        ]
    ).to_parquet(paths.raw / "rosters.parquet", index=False)
    pd.DataFrame(
        [
            _passing_row(2023, 1, "A", "qb_a", 100),
            _passing_row(2023, 1, "A", "qb_backup", 10),
            _passing_row(2023, 1, "B", "qb_b_old", 50),
            _passing_row(2024, 1, "A", "qb_a", 30),
            _passing_row(2024, 2, "A", "qb_backup", 10),
            _passing_row(2024, 1, "B", "qb_b_new", 20),
        ]
    ).to_parquet(paths.raw / "player_week_stats.parquet", index=False)

    outputs = build_curated_tables(paths)

    continuity = pd.read_parquet(outputs["team_continuity"])
    stats = pd.read_parquet(outputs["team_game_stats"])
    week_one_a = stats.loc[
        (stats["season"] == 2024) & (stats["week"] == 1) & (stats["team"] == "A")
    ].iloc[0]
    week_three_a = stats.loc[
        (stats["season"] == 2024) & (stats["week"] == 3) & (stats["team"] == "A")
    ].iloc[0]
    week_one_b = stats.loc[
        (stats["season"] == 2024) & (stats["week"] == 1) & (stats["team"] == "B")
    ].iloc[0]

    assert len(continuity) == 6
    assert week_one_a["roster_return_rate"] == 2 / 3
    assert week_one_a["position_group_return_rate"] == 2 / 3
    assert week_one_a["primary_qb_continuity"] == 1.0
    assert week_one_a["current_season_qb_stability"] == 0.0
    assert week_three_a["current_season_qb_stability"] == 0.75
    assert week_one_b["primary_qb_continuity"] == 0.0


def test_build_curated_tables_missing_raw_files_has_fetch_hint(tmp_path) -> None:
    paths = ProjectPaths(tmp_path)
    paths.ensure()

    with pytest.raises(FileNotFoundError, match="nflpred data fetch"):
        build_curated_tables(paths)
