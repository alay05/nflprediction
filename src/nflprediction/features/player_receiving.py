from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nflprediction.paths import ProjectPaths
from nflprediction.utils import ensure_no_betting_columns, is_betting_column

RECEIVING_POSITIONS = ("WR", "TE", "RB", "FB")
ROLLING_WINDOWS = (3, 5, 8)
DEFAULT_EWM_HALFLIFE = 6
SCHEDULE_TEAM_ALIASES = {
    "ARZ": "ARI",
    "JAC": "JAX",
    "LAR": "LA",
    "OAK": "LV",
    "SD": "LAC",
    "STL": "LA",
}

BASE_OUTPUT_COLUMNS = (
    "game_id",
    "season",
    "week",
    "player_id",
    "player_display_name",
    "position",
    "team",
    "opponent_team",
    "targets",
    "receptions",
    "receiving_yards",
)
USAGE_STATS = (
    "targets",
    "receptions",
    "receiving_yards",
    "receiving_air_yards",
    "target_share",
    "air_yards_share",
    "wopr",
)
REQUIRED_RAW_COLUMNS = (
    *BASE_OUTPUT_COLUMNS,
    "season_type",
    "receiving_air_yards",
    "target_share",
    "air_yards_share",
    "wopr",
)


def build_player_receiving_games(paths: ProjectPaths) -> Path:
    """Build leakage-safe player receiving game features and write a parquet table."""
    paths.ensure()
    input_path = paths.raw / "player_week_stats.parquet"
    output_path = paths.processed / "player_receiving_games.parquet"

    player_weeks = pd.read_parquet(input_path)
    player_games = _normalize_player_weeks(player_weeks, paths)
    featured_games = _build_player_history_features(player_games)

    result_columns = [*BASE_OUTPUT_COLUMNS, *_feature_columns()]
    result = featured_games.loc[featured_games["_active_usage_pool"], result_columns].copy()
    result = _drop_betting_columns(result)
    ensure_no_betting_columns(result.columns)
    result = result.sort_values(["season", "week", "game_id", "player_id"]).reset_index(
        drop=True
    )
    result.to_parquet(output_path, index=False)
    return output_path


def _normalize_player_weeks(player_weeks: pd.DataFrame, paths: ProjectPaths) -> pd.DataFrame:
    weeks = _drop_betting_columns(player_weeks.copy())
    _require_columns(weeks, REQUIRED_RAW_COLUMNS)

    weeks["season_type"] = weeks["season_type"].astype(str).str.upper()
    weeks["position"] = weeks["position"].astype(str).str.upper()

    regular_mask = weeks["season_type"].isin({"REG", "REGULAR"})
    position_mask = weeks["position"].isin(RECEIVING_POSITIONS)
    selected_columns = _unique_columns([*BASE_OUTPUT_COLUMNS, *USAGE_STATS])
    weeks = weeks.loc[regular_mask & position_mask, selected_columns].copy().reset_index(drop=True)

    for column in ("season", "week", *USAGE_STATS):
        weeks[column] = pd.to_numeric(weeks[column], errors="coerce")
    weeks = _fill_missing_game_ids(weeks, paths)
    return weeks


def _fill_missing_game_ids(weeks: pd.DataFrame, paths: ProjectPaths) -> pd.DataFrame:
    if not weeks["game_id"].isna().any():
        return weeks

    games_path = paths.processed / "games.parquet"
    if not games_path.exists():
        return weeks

    games = pd.read_parquet(games_path)
    schedule_columns = ("game_id", "season", "week", "home_team", "away_team")
    if any(column not in games.columns for column in schedule_columns):
        return weeks

    game_map = _schedule_game_id_map(games[list(schedule_columns)])
    keyed_weeks = weeks.reset_index(names="_week_order")
    keyed_weeks = keyed_weeks.merge(
        game_map,
        on=["season", "week", "team", "opponent_team"],
        how="left",
    ).sort_values("_week_order").reset_index(drop=True)

    filled = weeks.copy().reset_index(drop=True)
    filled["game_id"] = filled["game_id"].combine_first(keyed_weeks["mapped_game_id"])
    return filled


def _schedule_game_id_map(games: pd.DataFrame) -> pd.DataFrame:
    schedule = games.copy()
    schedule["season"] = pd.to_numeric(schedule["season"], errors="coerce")
    schedule["week"] = pd.to_numeric(schedule["week"], errors="coerce")

    home_map = pd.DataFrame(
        {
            "season": schedule["season"],
            "week": schedule["week"],
            "team": _normalize_schedule_team(schedule["home_team"]),
            "opponent_team": _normalize_schedule_team(schedule["away_team"]),
            "mapped_game_id": schedule["game_id"],
        }
    )
    away_map = pd.DataFrame(
        {
            "season": schedule["season"],
            "week": schedule["week"],
            "team": _normalize_schedule_team(schedule["away_team"]),
            "opponent_team": _normalize_schedule_team(schedule["home_team"]),
            "mapped_game_id": schedule["game_id"],
        }
    )
    return pd.concat([home_map, away_map], ignore_index=True)


def _normalize_schedule_team(teams: pd.Series) -> pd.Series:
    return teams.astype(str).replace(SCHEDULE_TEAM_ALIASES)


def _build_player_history_features(player_games: pd.DataFrame) -> pd.DataFrame:
    sort_columns = ["player_id", "season", "week", "game_id"]
    games = player_games.sort_values(sort_columns).reset_index(drop=True).copy()
    games["_row_order"] = np.arange(len(games))

    targets_for_history = games["targets"].fillna(0.0)
    target_games = (targets_for_history > 0).astype("int64")
    player_season_keys = [games["player_id"], games["season"]]

    feature_frames = [
        games[["_row_order", *BASE_OUTPUT_COLUMNS]].copy(),
        games.groupby(["player_id", "season"]).cumcount().rename("games_played_so_far").to_frame(),
        (
            target_games.groupby(player_season_keys).cumsum() - target_games
        ).rename("games_with_target_so_far").to_frame(),
        (
            targets_for_history.groupby(player_season_keys).cumsum() - targets_for_history
        ).rename("targets_so_far").to_frame(),
        _season_to_date_average_features(games),
        _position_features(games),
        _rolling_player_features(games),
    ]
    features = pd.concat(feature_frames, axis=1)

    carryover = _prior_season_carryover(games)
    features = features.merge(carryover, on=["player_id", "season"], how="left")

    feature_columns = _feature_columns()
    features[feature_columns] = features[feature_columns].fillna(0.0)
    features["_active_usage_pool"] = (
        (features["targets_so_far"] > 0)
        | (features["prior_season_targets"] >= 8)
        | (features["prior_season_games_with_target"] >= 3)
    )
    return features.sort_values("_row_order").drop(columns="_row_order").reset_index(drop=True)


def _season_to_date_average_features(games: pd.DataFrame) -> pd.DataFrame:
    grouped = games.groupby(["player_id", "season"], group_keys=False)
    games_played_so_far = grouped.cumcount().astype(float)
    averages: dict[str, pd.Series] = {}
    for stat in USAGE_STATS:
        values = games[stat].fillna(0.0)
        stat_so_far = values.groupby([games["player_id"], games["season"]]).cumsum() - values
        averages[f"{stat}_season_to_date_average"] = stat_so_far.div(
            games_played_so_far.replace(0.0, np.nan)
        )
    return pd.DataFrame(averages, index=games.index)


def _position_features(games: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            f"position_{position}": games["position"].eq(position).astype("int8")
            for position in RECEIVING_POSITIONS
        },
        index=games.index,
    )


def _rolling_player_features(games: pd.DataFrame) -> pd.DataFrame:
    grouped_players = games.groupby("player_id", group_keys=False)
    feature_frames: list[pd.DataFrame] = []
    for stat in USAGE_STATS:
        shifted = grouped_players[stat].shift(1)
        for window in ROLLING_WINDOWS:
            feature_frames.append(
                shifted.groupby(games["player_id"])
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
                .rename(f"{stat}_roll{window}")
                .to_frame()
            )
            if window == 3:
                feature_frames.append(
                    shifted.groupby(games["player_id"])
                    .rolling(window=window, min_periods=1)
                    .mean()
                    .reset_index(level=0, drop=True)
                    .rename(f"{stat}_last3_average")
                    .to_frame()
                )
        feature_frames.append(
            shifted.groupby(games["player_id"])
            .ewm(halflife=DEFAULT_EWM_HALFLIFE, adjust=False, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .rename(f"{stat}_ewm_hl{DEFAULT_EWM_HALFLIFE}")
            .to_frame()
        )
    return pd.concat(feature_frames, axis=1)


def _prior_season_carryover(games: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "player_id",
        "season",
        "prior_season_targets",
        "prior_season_games_with_target",
        *[f"{stat}_prior_season_final8" for stat in USAGE_STATS],
        *[f"{stat}_prior_season_final8_average" for stat in USAGE_STATS],
    ]
    rows: list[dict[str, object]] = []
    for (player_id, season), group in games.groupby(["player_id", "season"]):
        ordered = group.sort_values(["season", "week", "game_id"])
        final_games = ordered.tail(8)
        row: dict[str, object] = {
            "player_id": player_id,
            "season": int(season) + 1,
            "prior_season_targets": ordered["targets"].fillna(0.0).sum(),
            "prior_season_games_with_target": int((ordered["targets"].fillna(0.0) > 0).sum()),
        }
        for stat in USAGE_STATS:
            final8_average = final_games[stat].fillna(0.0).mean()
            row[f"{stat}_prior_season_final8"] = final8_average
            row[f"{stat}_prior_season_final8_average"] = final8_average
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def _feature_columns() -> list[str]:
    columns = [
        "games_played_so_far",
        "games_with_target_so_far",
        "targets_so_far",
        *[f"position_{position}" for position in RECEIVING_POSITIONS],
        "prior_season_targets",
        "prior_season_games_with_target",
        *[f"{stat}_prior_season_final8" for stat in USAGE_STATS],
        *[f"{stat}_prior_season_final8_average" for stat in USAGE_STATS],
        *[f"{stat}_season_to_date_average" for stat in USAGE_STATS],
    ]
    for stat in USAGE_STATS:
        for window in ROLLING_WINDOWS:
            columns.append(f"{stat}_roll{window}")
            if window == 3:
                columns.append(f"{stat}_last3_average")
        columns.append(f"{stat}_ewm_hl{DEFAULT_EWM_HALFLIFE}")
    return columns


def _drop_betting_columns(frame: pd.DataFrame) -> pd.DataFrame:
    betting_cols = [col for col in frame.columns if is_betting_column(str(col))]
    if betting_cols:
        return frame.drop(columns=betting_cols)
    return frame


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def _unique_columns(columns: list[str]) -> list[str]:
    return list(dict.fromkeys(columns))


__all__ = ["build_player_receiving_games"]
