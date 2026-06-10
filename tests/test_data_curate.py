from __future__ import annotations

import pandas as pd
import pytest

from nflprediction.data.curate import build_curated_tables
from nflprediction.paths import ProjectPaths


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


def test_build_curated_tables_missing_raw_files_has_fetch_hint(tmp_path) -> None:
    paths = ProjectPaths(tmp_path)
    paths.ensure()

    with pytest.raises(FileNotFoundError, match="nflpred data fetch"):
        build_curated_tables(paths)
