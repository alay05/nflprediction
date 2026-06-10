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
    if "epa" not in pbp_work:
        pbp_work["epa"] = 0.0
    if "success" not in pbp_work:
        pbp_work["success"] = pbp_work["epa"].gt(0).astype("int64")
    pbp_work["turnover"] = _turnover_series(pbp_work)
    pbp_work["offensive_play"] = _offensive_play_series(pbp_work)
    pbp_work["pass_attempt"] = _numeric_column(pbp_work, "pass_attempt")
    pbp_work["sack"] = _numeric_column(pbp_work, "sack")
    pbp_work["explosive_play"] = (
        pbp_work["offensive_play"].eq(1) & pbp_work["yards_gained"].ge(20)
    ).astype("int64")

    offensive = pbp_work.loc[pbp_work["offensive_play"].eq(1)].copy()

    grouped = (
        offensive.dropna(subset=["posteam"])
        .groupby(["game_id", "posteam"], dropna=False)
        .agg(
            offensive_plays=("offensive_play", "sum"),
            total_yards=("yards_gained", "sum"),
            turnovers=("turnover", "sum"),
            total_epa=("epa", "sum"),
            epa_per_play=("epa", "mean"),
            success_rate=("success", "mean"),
            pass_attempts=("pass_attempt", "sum"),
            explosive_plays=("explosive_play", "sum"),
            sacks_allowed=("sack", "sum"),
        )
        .reset_index()
    )
    grouped["pass_rate"] = _safe_rate(grouped["pass_attempts"], grouped["offensive_plays"])
    grouped["explosive_play_rate"] = _safe_rate(
        grouped["explosive_plays"],
        grouped["offensive_plays"],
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
    output["offensive_plays"] = output["offensive_plays"].fillna(0).astype("int64")
    output["sacks_allowed"] = output["sacks_allowed"].fillna(0).astype("int64")
    numeric_defaults = [
        "total_epa",
        "epa_per_play",
        "success_rate",
        "pass_rate",
        "explosive_play_rate",
        "scoring_margin",
        "yardage_margin",
        "epa_margin",
    ]
    output[numeric_defaults] = output[numeric_defaults].fillna(0.0).astype("float64")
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
    opponent = str(game[f"{opponent_side}_team"])
    opponent_stats = stats_by_key.get((game_id, opponent), {})
    points = game[f"{team_side}_score"]
    opponent_points = game[f"{opponent_side}_score"]
    total_yards = stats.get("total_yards", 0)
    opponent_total_yards = opponent_stats.get("total_yards", 0)
    total_epa = stats.get("total_epa", 0.0)
    opponent_total_epa = opponent_stats.get("total_epa", 0.0)
    return {
        "game_id": game_id,
        "season": game["season"],
        "week": game["week"],
        "team": team,
        "opponent": opponent,
        "is_home": team_side == "home",
        "points": points,
        "opponent_points": opponent_points,
        "scoring_margin": _numeric_value(points) - _numeric_value(opponent_points),
        "offensive_plays": stats.get("offensive_plays", 0),
        "total_yards": total_yards,
        "opponent_total_yards": opponent_total_yards,
        "yardage_margin": _numeric_value(total_yards) - _numeric_value(opponent_total_yards),
        "turnovers": stats.get("turnovers", 0),
        "total_epa": total_epa,
        "opponent_total_epa": opponent_total_epa,
        "epa_margin": _numeric_value(total_epa) - _numeric_value(opponent_total_epa),
        "epa_per_play": stats.get("epa_per_play", 0.0),
        "success_rate": stats.get("success_rate", 0.0),
        "pass_rate": stats.get("pass_rate", 0.0),
        "explosive_play_rate": stats.get("explosive_play_rate", 0.0),
        "sacks_allowed": stats.get("sacks_allowed", 0),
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


def _offensive_play_series(frame: pd.DataFrame) -> pd.Series:
    if "pass_attempt" not in frame and "rush_attempt" not in frame:
        return frame["posteam"].notna().astype("int64")
    pass_attempt = _numeric_column(frame, "pass_attempt")
    rush_attempt = _numeric_column(frame, "rush_attempt")
    return pass_attempt.add(rush_attempt, fill_value=0).gt(0).astype("int64")


def _numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    if column in frame:
        return pd.to_numeric(frame[column], errors="coerce").fillna(0)
    return pd.Series([0] * len(frame), index=frame.index, dtype="int64")


def _safe_rate(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    rate = numerator.divide(denominator.where(denominator.ne(0)))
    return rate.fillna(0.0)


def _numeric_value(value: Any) -> float:
    if pd.isna(value):
        return 0.0
    return float(value)
