from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nflprediction.paths import ProjectPaths
from nflprediction.utils import is_betting_column

ROLLING_WINDOWS = (3, 5, 8)
DEFAULT_EWM_HALFLIFE = 6
CONTINUITY_COLUMNS = (
    "roster_return_rate",
    "position_group_return_rate",
    "primary_qb_continuity",
    "current_season_qb_stability",
)
_NON_FEATURE_NUMERIC_COLUMNS = {
    "season",
    "week",
    "game_id",
    "team_id",
    "team",
    "opponent",
    "home_team",
    "away_team",
}


def build_training_games(paths: ProjectPaths, target: str = "home_win") -> Path:
    """Build leakage-safe pregame features and write training_games.parquet."""
    if target != "home_win":
        raise ValueError("Only target='home_win' is supported")

    paths.ensure()
    games_path = paths.processed / "games.parquet"
    stats_path = paths.processed / "team_game_stats.parquet"
    output_path = paths.processed / "training_games.parquet"

    games = pd.read_parquet(games_path)
    team_stats = pd.read_parquet(stats_path)

    games = _normalize_games(games)
    team_stats = _normalize_team_stats(team_stats, games)

    regular_games = _regular_season_games(games)
    prediction_games = regular_games.loc[
        regular_games["home_score"].notna()
        & regular_games["away_score"].notna()
        & (regular_games["home_score"] != regular_games["away_score"])
    ].copy()
    prediction_games[target] = (
        prediction_games["home_score"] > prediction_games["away_score"]
    ).astype("int8")

    regular_stats = _regular_season_team_stats(team_stats)
    stat_columns = _stat_columns(regular_stats)
    team_features = _build_team_history_features(regular_stats, stat_columns)

    home_features = _side_features(prediction_games, team_features, side="home")
    away_features = _side_features(prediction_games, team_features, side="away")

    result = pd.concat(
        [
            prediction_games[_base_output_columns(prediction_games) + [target]].reset_index(
                drop=True
            ),
            home_features.reset_index(drop=True),
            away_features.reset_index(drop=True),
        ],
        axis=1,
    )
    result = _add_differentials(result)
    result = _drop_betting_columns(result)
    result = result.sort_values(_sort_columns(result)).reset_index(drop=True)
    result.to_parquet(output_path, index=False)
    return output_path


def _normalize_games(games: pd.DataFrame) -> pd.DataFrame:
    games = games.copy()
    rename_map = {
        "gameday": "game_date",
        "game_date_time": "game_date",
        "season_type": "game_type",
        "home_points": "home_score",
        "away_points": "away_score",
        "home_team_score": "home_score",
        "away_team_score": "away_score",
    }
    games = games.rename(
        columns={old: new for old, new in rename_map.items() if old in games.columns}
    )
    _require_columns(games, ("game_id", "season", "week", "home_team", "away_team"))

    if "game_type" not in games.columns:
        games["game_type"] = "REG"
    if "game_date" in games.columns:
        games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce")
    else:
        games["game_date"] = pd.NaT
    if "home_score" not in games.columns:
        games["home_score"] = np.nan
    if "away_score" not in games.columns:
        games["away_score"] = np.nan
    return games


def _normalize_team_stats(team_stats: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    stats = team_stats.copy()
    rename_map = {
        "recent_team": "team",
        "posteam": "team",
        "club_code": "team",
        "gameday": "game_date",
        "season_type": "game_type",
    }
    stats = stats.rename(
        columns={old: new for old, new in rename_map.items() if old in stats.columns}
    )
    _require_columns(stats, ("game_id", "team"))

    game_cols = ["game_id", "season", "week", "game_type", "game_date", "home_team", "away_team"]
    missing_game_cols = [
        col for col in ("season", "week", "game_type", "game_date") if col not in stats.columns
    ]
    if missing_game_cols:
        stats = stats.merge(
            games[[col for col in game_cols if col in games.columns]],
            on="game_id",
            how="left",
        )
        for col in missing_game_cols:
            merged_col = f"{col}_y"
            if merged_col in stats.columns:
                stats[col] = stats[merged_col]
    for col in ("season", "week", "game_type", "game_date"):
        if f"{col}_x" in stats.columns:
            stats[col] = stats[f"{col}_x"].combine_first(stats.get(f"{col}_y"))
    drop_cols = [col for col in stats.columns if col.endswith(("_x", "_y"))]
    if drop_cols:
        stats = stats.drop(columns=drop_cols)

    _require_columns(stats, ("season", "week"))
    if "game_type" not in stats.columns:
        stats["game_type"] = "REG"
    if "game_date" in stats.columns:
        stats["game_date"] = pd.to_datetime(stats["game_date"], errors="coerce")
    else:
        stats["game_date"] = pd.NaT
    stats["team"] = stats["team"].astype(str)
    return stats


def _regular_season_games(games: pd.DataFrame) -> pd.DataFrame:
    return games.loc[games["game_type"].astype(str).str.upper().isin({"REG", "REGULAR"})].copy()


def _regular_season_team_stats(team_stats: pd.DataFrame) -> pd.DataFrame:
    regular_mask = team_stats["game_type"].astype(str).str.upper().isin({"REG", "REGULAR"})
    return team_stats.loc[regular_mask].copy()


def _stat_columns(team_stats: pd.DataFrame) -> list[str]:
    numeric_cols = list(team_stats.select_dtypes(include="number").columns)
    return [
        col
        for col in numeric_cols
        if col not in _NON_FEATURE_NUMERIC_COLUMNS and not _is_betting_column(col)
    ]


def _build_team_history_features(team_stats: pd.DataFrame, stat_columns: list[str]) -> pd.DataFrame:
    sort_cols = _sort_columns(team_stats)
    stats = team_stats.sort_values(["team", *sort_cols, "game_id"]).copy()
    stats["_row_order"] = np.arange(len(stats))
    stats["games_played_so_far"] = stats.groupby(["team", "season"]).cumcount()
    stats["rest_days"] = _prior_rest_days(stats)

    grouped = stats.groupby("team", group_keys=False)
    feature_frames = [
        stats[
            [
                "_row_order",
                "game_id",
                "team",
                "season",
                "week",
                "games_played_so_far",
                "rest_days",
            ]
        ].copy()
    ]
    for column in CONTINUITY_COLUMNS:
        if column in stats.columns and pd.api.types.is_numeric_dtype(stats[column]):
            feature_frames.append(grouped[column].shift(1).rename(column).to_frame())
        else:
            feature_frames.append(
                pd.Series(
                    _neutral_continuity_default(column),
                    index=stats.index,
                    name=column,
                ).to_frame()
            )

    for stat in stat_columns:
        shifted = grouped[stat].shift(1)
        for window in ROLLING_WINDOWS:
            feature_frames.append(
                shifted.groupby(stats["team"])
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
                .rename(f"{stat}_roll{window}")
                .to_frame()
            )
        feature_frames.append(
            shifted.groupby(stats["team"])
            .ewm(halflife=DEFAULT_EWM_HALFLIFE, adjust=False, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .rename(f"{stat}_ewm_hl{DEFAULT_EWM_HALFLIFE}")
            .to_frame()
        )

    features = pd.concat(feature_frames, axis=1)
    if stat_columns:
        carryover = _prior_season_carryover(stats, stat_columns)
        features = features.merge(carryover, on=["team", "season"], how="left")
    features = features.sort_values("_row_order").drop(columns="_row_order").reset_index(drop=True)

    for column in CONTINUITY_COLUMNS:
        if column not in features.columns:
            features[column] = _neutral_continuity_default(column)

    numeric_feature_cols = [
        col
        for col in features.select_dtypes(include="number").columns
        if col not in {"season", "week"}
    ]
    features[numeric_feature_cols] = features[numeric_feature_cols].fillna(0.0)
    return features


def _prior_rest_days(stats: pd.DataFrame) -> pd.Series:
    previous_game_date = stats.groupby("team")["game_date"].shift(1)
    rest_days = (stats["game_date"] - previous_game_date).dt.days
    return rest_days.fillna(7.0)


def _prior_season_carryover(stats: pd.DataFrame, stat_columns: list[str]) -> pd.DataFrame:
    if not stat_columns:
        return stats[["team", "season"]].drop_duplicates()

    rows: list[dict[str, Any]] = []
    for (team, season), group in stats.groupby(["team", "season"]):
        final_games = group.sort_values(_sort_columns(group)).tail(8)
        row: dict[str, Any] = {"team": team, "season": int(season) + 1}
        for stat in stat_columns:
            row[f"{stat}_prior_season_final8"] = final_games[stat].mean()
        rows.append(row)

    if not rows:
        return stats[["team", "season"]].drop_duplicates()
    return pd.DataFrame(rows)


def _side_features(games: pd.DataFrame, team_features: pd.DataFrame, side: str) -> pd.DataFrame:
    team_col = f"{side}_team"
    merged = games[["game_id", team_col]].merge(
        team_features,
        left_on=["game_id", team_col],
        right_on=["game_id", "team"],
        how="left",
    )
    merged = merged.drop(columns=[team_col, "team", "game_id", "season", "week"], errors="ignore")
    merged = merged.add_prefix(f"{side}_")
    numeric_cols = merged.select_dtypes(include="number").columns
    merged[numeric_cols] = merged[numeric_cols].fillna(0.0)
    return merged


def _add_differentials(result: pd.DataFrame) -> pd.DataFrame:
    blocked_suffixes = {
        "score",
        "points",
        "team",
        "win",
        "winner",
        "result",
        "game_id",
        "game_date",
    }
    differentials: dict[str, pd.Series] = {}
    for home_col in [col for col in result.columns if col.startswith("home_")]:
        suffix = home_col.removeprefix("home_")
        if suffix in blocked_suffixes:
            continue
        away_col = f"away_{suffix}"
        if away_col in result.columns and pd.api.types.is_numeric_dtype(result[home_col]):
            differentials[f"diff_{suffix}"] = result[home_col] - result[away_col]
    if not differentials:
        return result
    return pd.concat([result, pd.DataFrame(differentials, index=result.index)], axis=1)


def _base_output_columns(games: pd.DataFrame) -> list[str]:
    candidates = [
        "game_id",
        "season",
        "week",
        "game_date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
    ]
    return [col for col in candidates if col in games.columns]


def _sort_columns(frame: pd.DataFrame) -> list[str]:
    columns = []
    if "season" in frame.columns:
        columns.append("season")
    if "week" in frame.columns:
        columns.append("week")
    if "game_date" in frame.columns:
        columns.append("game_date")
    return columns


def _drop_betting_columns(frame: pd.DataFrame) -> pd.DataFrame:
    betting_cols = [col for col in frame.columns if _is_betting_column(col)]
    if betting_cols:
        return frame.drop(columns=betting_cols)
    return frame


def _is_betting_column(column: str) -> bool:
    return is_betting_column(column)


def _neutral_continuity_default(column: str) -> float:
    if column in {"roster_return_rate", "position_group_return_rate", "primary_qb_continuity"}:
        return 1.0
    return 0.0


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
