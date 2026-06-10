from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from nflprediction.data.contracts import GAMES_CONTRACT, TEAM_GAME_STATS_CONTRACT
from nflprediction.paths import ProjectPaths

FETCH_HINT = "Run `nflpred data fetch --seasons 2010:2025` first."


def build_curated_tables(paths: ProjectPaths) -> dict[str, Path]:
    """Build prediction-only curated tables from local raw nflverse files."""
    paths.ensure()
    schedules_path = _required_raw_path(paths, "schedules")
    pbp_path = _required_raw_path(paths, "pbp")

    schedules = pd.read_parquet(schedules_path)
    pbp = pd.read_parquet(pbp_path)

    games = _curate_games(schedules)
    team_game_stats = _curate_team_game_stats(games, pbp)

    games_path = paths.processed / "games.parquet"
    team_game_stats_path = paths.processed / "team_game_stats.parquet"
    games.to_parquet(games_path, index=False)
    team_game_stats.to_parquet(team_game_stats_path, index=False)

    return {
        "games": games_path,
        "team_game_stats": team_game_stats_path,
    }


def _required_raw_path(paths: ProjectPaths, dataset_name: str) -> Path:
    path = paths.raw / f"{dataset_name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing raw nflverse file: {path}. {FETCH_HINT}")
    return path


def _curate_games(schedules: pd.DataFrame) -> pd.DataFrame:
    frame = schedules.copy()
    game_date_column = _first_existing(frame, ("game_date", "gameday", "date"))
    if game_date_column is None:
        raise ValueError("schedules raw data must include one of: game_date, gameday, date")

    output = pd.DataFrame(
        {
            "game_id": _required_column(frame, "game_id"),
            "season": _required_column(frame, "season"),
            "week": _required_column(frame, "week"),
            "game_type": frame.get("game_type", "REG"),
            "game_date": frame[game_date_column],
            "home_team": _required_column(frame, "home_team"),
            "away_team": _required_column(frame, "away_team"),
            "home_score": _optional_column(frame, "home_score"),
            "away_score": _optional_column(frame, "away_score"),
        }
    )
    output = output[output["game_type"].eq("REG")].reset_index(drop=True)
    output["season"] = output["season"].astype("int64")
    output["week"] = output["week"].astype("int64")
    GAMES_CONTRACT.validate(output)
    return output


def _curate_team_game_stats(games: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    if "posteam" not in pbp:
        raise ValueError("pbp raw data must include posteam")

    pbp_work = pbp.copy()
    if "game_id" not in pbp_work:
        raise ValueError("pbp raw data must include game_id")
    if "yards_gained" not in pbp_work:
        pbp_work["yards_gained"] = 0
    pbp_work["turnover"] = _turnover_series(pbp_work)

    grouped = (
        pbp_work.dropna(subset=["posteam"])
        .groupby(["game_id", "posteam"], dropna=False)
        .agg(total_yards=("yards_gained", "sum"), turnovers=("turnover", "sum"))
        .reset_index()
    )
    stats_by_key: dict[tuple[str, str], Mapping[str, Any]] = {
        (str(row["game_id"]), str(row["posteam"])): row for row in grouped.to_dict("records")
    }

    rows: list[dict[str, Any]] = []
    for game in games.to_dict("records"):
        rows.append(_team_row(game, stats_by_key, team_side="home"))
        rows.append(_team_row(game, stats_by_key, team_side="away"))

    output = pd.DataFrame(rows)
    output["season"] = output["season"].astype("int64")
    output["week"] = output["week"].astype("int64")
    output["is_home"] = output["is_home"].astype("bool")
    output["total_yards"] = output["total_yards"].fillna(0).astype("int64")
    output["turnovers"] = output["turnovers"].fillna(0).astype("int64")
    TEAM_GAME_STATS_CONTRACT.validate(output)
    return output


def _team_row(
    game: Mapping[str, Any],
    stats_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    team_side: str,
) -> dict[str, Any]:
    opponent_side = "away" if team_side == "home" else "home"
    team = str(game[f"{team_side}_team"])
    game_id = str(game["game_id"])
    stats = stats_by_key.get((game_id, team), {})
    return {
        "game_id": game_id,
        "season": game["season"],
        "week": game["week"],
        "team": team,
        "opponent": game[f"{opponent_side}_team"],
        "is_home": team_side == "home",
        "points": game[f"{team_side}_score"],
        "total_yards": stats.get("total_yards", 0),
        "turnovers": stats.get("turnovers", 0),
    }


def _first_existing(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in frame:
            return candidate
    return None


def _required_column(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        raise ValueError(f"raw data is missing required column: {column}")
    return frame[column]


def _optional_column(frame: pd.DataFrame, column: str) -> pd.Series:
    if column in frame:
        return frame[column]
    return pd.Series([pd.NA] * len(frame), index=frame.index)


def _turnover_series(frame: pd.DataFrame) -> pd.Series:
    if "turnover" in frame:
        return frame["turnover"].fillna(0).astype("int64")

    components: list[pd.Series] = []
    for column in ("interception", "fumble_lost"):
        if column in frame:
            components.append(frame[column].fillna(0).astype("int64"))
    if components:
        total = components[0].copy()
        for component in components[1:]:
            total = total.add(component, fill_value=0)
        return total.astype("int64")

    return pd.Series([0] * len(frame), index=frame.index, dtype="int64")
