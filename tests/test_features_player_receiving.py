from __future__ import annotations

import pandas as pd

from nflprediction.features.player_receiving import build_player_receiving_games
from nflprediction.paths import ProjectPaths


def _paths(tmp_path) -> ProjectPaths:
    paths = ProjectPaths(root=tmp_path)
    paths.ensure()
    return paths


def _write_player_week_stats(paths: ProjectPaths, frame: pd.DataFrame) -> None:
    frame = frame.copy()
    if "player_display_name" not in frame:
        frame["player_display_name"] = frame["player_name"]
    else:
        frame["player_display_name"] = frame["player_display_name"].fillna(frame["player_name"])
    if "team" not in frame:
        frame["team"] = frame["recent_team"]
    else:
        frame["team"] = frame["team"].fillna(frame["recent_team"])
    frame["receiving_air_yards"] = frame.get("receiving_air_yards", frame["receiving_yards"])
    frame["target_share"] = frame.get("target_share", frame["targets"] / 10.0)
    frame["air_yards_share"] = frame.get("air_yards_share", frame["receiving_yards"] / 1000.0)
    frame["wopr"] = frame.get("wopr", frame["target_share"] + frame["air_yards_share"])
    frame.to_parquet(paths.raw / "player_week_stats.parquet", index=False)


def _base_player_week_stats() -> pd.DataFrame:
    rows = [
        {
            "player_id": "established_wr",
            "player_name": "Established WR",
            "recent_team": "AAA",
            "opponent_team": "BBB",
            "season": 2023,
            "week": 17,
            "season_type": "REG",
            "position": "WR",
            "game_id": "2023_17_AAA_BBB",
            "targets": 8,
            "receptions": 4,
            "receiving_yards": 80,
        },
        {
            "player_id": "established_wr",
            "player_name": "Established WR",
            "recent_team": "AAA",
            "opponent_team": "BBB",
            "season": 2024,
            "week": 1,
            "season_type": "REG",
            "position": "WR",
            "game_id": "2024_01_AAA_BBB",
            "targets": 5,
            "receptions": 3,
            "receiving_yards": 50,
        },
        {
            "player_id": "established_wr",
            "player_name": "Established WR",
            "recent_team": "AAA",
            "opponent_team": "CCC",
            "season": 2024,
            "week": 2,
            "season_type": "REG",
            "position": "WR",
            "game_id": "2024_02_AAA_CCC",
            "targets": 99,
            "receptions": 44,
            "receiving_yards": 999,
        },
        {
            "player_id": "breakout_te",
            "player_name": "Breakout TE",
            "recent_team": "BBB",
            "opponent_team": "AAA",
            "season": 2024,
            "week": 2,
            "season_type": "REG",
            "position": "TE",
            "game_id": "2024_02_BBB_AAA",
            "targets": 9,
            "receptions": 6,
            "receiving_yards": 72,
        },
        {
            "player_id": "breakout_te",
            "player_name": "Breakout TE",
            "recent_team": "BBB",
            "opponent_team": "CCC",
            "season": 2024,
            "week": 3,
            "season_type": "REG",
            "position": "TE",
            "game_id": "2024_03_BBB_CCC",
            "targets": 7,
            "receptions": 5,
            "receiving_yards": 61,
        },
    ]
    return pd.DataFrame(rows)


def test_player_receiving_games_keep_regular_season_skill_positions_only(tmp_path) -> None:
    paths = _paths(tmp_path)
    frame = pd.concat(
        [
            _base_player_week_stats(),
            pd.DataFrame(
                [
                    {
                        "player_id": "receiving_rb",
                        "player_name": "Receiving RB",
                        "recent_team": "AAA",
                        "opponent_team": "BBB",
                        "season": 2023,
                        "week": 18,
                        "season_type": "REG",
                        "position": "RB",
                        "game_id": "2023_18_AAA_BBB",
                        "targets": 3,
                        "receptions": 3,
                        "receiving_yards": 18,
                    },
                    {
                        "player_id": "receiving_fb",
                        "player_name": "Receiving FB",
                        "recent_team": "AAA",
                        "opponent_team": "BBB",
                        "season": 2023,
                        "week": 18,
                        "season_type": "REG",
                        "position": "FB",
                        "game_id": "2023_18_AAA_BBB",
                        "targets": 2,
                        "receptions": 1,
                        "receiving_yards": 8,
                    },
                    {
                        "player_id": "passing_qb",
                        "player_name": "Passing QB",
                        "recent_team": "AAA",
                        "opponent_team": "BBB",
                        "season": 2023,
                        "week": 18,
                        "season_type": "REG",
                        "position": "QB",
                        "game_id": "2023_18_AAA_BBB",
                        "targets": 1,
                        "receptions": 1,
                        "receiving_yards": 5,
                    },
                    {
                        "player_id": "postseason_wr",
                        "player_name": "Postseason WR",
                        "recent_team": "AAA",
                        "opponent_team": "BBB",
                        "season": 2023,
                        "week": 19,
                        "season_type": "POST",
                        "position": "WR",
                        "game_id": "2023_19_AAA_BBB",
                        "targets": 5,
                        "receptions": 4,
                        "receiving_yards": 52,
                    },
                ]
            ),
        ],
        ignore_index=True,
    )
    _write_player_week_stats(paths, frame)

    output = build_player_receiving_games(paths)
    receiving_games = pd.read_parquet(output)

    assert output == paths.processed / "player_receiving_games.parquet"
    assert {"targets", "receptions", "receiving_yards"}.issubset(receiving_games.columns)
    assert set(receiving_games["position"].unique()).issubset({"WR", "TE", "RB", "FB"})
    assert "passing_qb" not in set(receiving_games["player_id"])
    assert "postseason_wr" not in set(receiving_games["player_id"])


def test_player_receiving_games_require_prior_usage_but_allow_week_one_carryover(
    tmp_path,
) -> None:
    paths = _paths(tmp_path)
    _write_player_week_stats(paths, _base_player_week_stats())

    output = build_player_receiving_games(paths)
    receiving_games = pd.read_parquet(output)
    emitted_rows = set(
        zip(
            receiving_games["player_id"],
            receiving_games["season"],
            receiving_games["week"],
            strict=True,
        )
    )

    assert ("established_wr", 2024, 1) in emitted_rows
    assert ("breakout_te", 2024, 2) not in emitted_rows
    assert ("breakout_te", 2024, 3) in emitted_rows


def test_player_receiving_features_do_not_include_same_game_usage(tmp_path) -> None:
    paths = _paths(tmp_path)
    _write_player_week_stats(paths, _base_player_week_stats())

    output = build_player_receiving_games(paths)
    receiving_games = pd.read_parquet(output)
    week_two = receiving_games.loc[
        (receiving_games["player_id"] == "established_wr")
        & (receiving_games["season"] == 2024)
        & (receiving_games["week"] == 2)
    ].iloc[0]

    target_feature_columns = _feature_columns(receiving_games, metric="target")
    reception_feature_columns = _feature_columns(receiving_games, metric="reception")
    yard_feature_columns = _feature_columns(receiving_games, metric="yard")

    assert target_feature_columns
    assert reception_feature_columns
    assert yard_feature_columns
    assert week_two[target_feature_columns].max() <= 10
    assert week_two[reception_feature_columns].max() <= 10
    assert week_two[yard_feature_columns].max() <= 100


def _feature_columns(frame: pd.DataFrame, metric: str) -> list[str]:
    actual_columns = {"targets", "receptions", "receiving_yards"}
    metadata_columns = {
        "game_id",
        "player_id",
        "player_name",
        "recent_team",
        "opponent_team",
        "season",
        "week",
        "season_type",
        "position",
    }
    columns = []
    for column in frame.columns:
        column_lower = column.lower()
        if column in actual_columns or column in metadata_columns:
            continue
        if metric not in column_lower:
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            columns.append(column)
    return columns
