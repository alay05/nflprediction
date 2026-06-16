from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from nflprediction.paths import ProjectPaths

RECEIVING_PROP_STATS = ("receiving_yards", "receptions", "targets")

CANONICAL_COLUMNS = (
    "source",
    "book",
    "snapshot_timestamp",
    "commence_time",
    "season",
    "week",
    "game_id",
    "player_id",
    "player_name",
    "team",
    "opponent_team",
    "stat_type",
    "line",
    "over_price",
    "under_price",
    "over_decimal",
    "under_decimal",
    "over_implied_probability",
    "under_implied_probability",
    "over_no_vig_probability",
    "under_no_vig_probability",
)
REQUIRED_COLUMNS = (
    "book",
    "snapshot_timestamp",
    "player_name",
    "stat_type",
    "line",
    "over_price",
    "under_price",
)
SORT_COLUMNS = (
    "season",
    "week",
    "game_id",
    "player_name",
    "stat_type",
    "book",
    "snapshot_timestamp",
)
ALIASES = {
    "source": ("source",),
    "book": ("book", "sportsbook", "bookmaker"),
    "snapshot_timestamp": ("snapshot_timestamp", "timestamp", "snapshot_time"),
    "commence_time": ("commence_time", "start_time", "game_time"),
    "season": ("season",),
    "week": ("week",),
    "game_id": ("game_id",),
    "player_id": ("player_id",),
    "player_name": ("player_name", "player", "name"),
    "team": ("team",),
    "opponent_team": ("opponent_team", "opponent"),
    "stat_type": ("stat_type", "market", "stat", "prop_type"),
    "line": ("line", "point", "total"),
    "over_price": ("over_price", "over_odds", "over"),
    "under_price": ("under_price", "under_odds", "under"),
}
STAT_TYPE_ALIASES = {
    "player_receiving_yards": "receiving_yards",
    "rec_yards": "receiving_yards",
    "receiving_yards": "receiving_yards",
    "player_receptions": "receptions",
    "receptions": "receptions",
    "player_targets": "targets",
    "targets": "targets",
}


def normalize_prop_markets(
    paths: ProjectPaths,
    input_path: Path,
    output_name: str = "prop_markets.parquet",
    stat_types: tuple[str, ...] | None = None,
) -> Path:
    """Normalize source market exports into the canonical prop-market table."""
    paths.processed.mkdir(parents=True, exist_ok=True)
    output_path = paths.processed / output_name

    markets = _read_markets(input_path)
    normalized = _normalize_columns(markets)
    _require_columns(normalized, REQUIRED_COLUMNS)

    normalized["snapshot_timestamp"] = pd.to_datetime(
        normalized["snapshot_timestamp"], errors="coerce", utc=True
    )
    if "commence_time" in normalized:
        normalized["commence_time"] = pd.to_datetime(
            normalized["commence_time"], errors="coerce", utc=True
        )

    normalized["stat_type"] = _normalize_stat_types(normalized["stat_type"])
    selected_stat_types = _normalize_requested_stat_types(stat_types or RECEIVING_PROP_STATS)
    normalized = normalized.loc[normalized["stat_type"].isin(selected_stat_types)].copy()

    for column in ("line", "over_price", "under_price", "season", "week"):
        if column in normalized:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

    _reject_invalid_required_values(normalized)

    normalized["over_decimal"] = normalized["over_price"].map(american_to_decimal)
    normalized["under_decimal"] = normalized["under_price"].map(american_to_decimal)
    normalized["over_implied_probability"] = normalized["over_price"].map(
        american_implied_probability
    )
    normalized["under_implied_probability"] = normalized["under_price"].map(
        american_implied_probability
    )
    probability_sum = (
        normalized["over_implied_probability"] + normalized["under_implied_probability"]
    )
    if (probability_sum <= 0).any():
        raise ValueError("Implied probabilities must sum to a positive value.")
    normalized["over_no_vig_probability"] = normalized["over_implied_probability"] / probability_sum
    normalized["under_no_vig_probability"] = (
        normalized["under_implied_probability"] / probability_sum
    )

    for column in CANONICAL_COLUMNS:
        if column not in normalized:
            normalized[column] = pd.NA

    result = normalized.loc[:, CANONICAL_COLUMNS].sort_values(
        list(SORT_COLUMNS), na_position="last"
    )
    result = result.reset_index(drop=True)
    result.to_parquet(output_path, index=False)
    return output_path


def american_to_decimal(odds: float) -> float:
    """Convert American odds to decimal odds."""
    _validate_american_odds(odds)
    if odds > 0:
        return 1.0 + odds / 100.0
    return 1.0 + 100.0 / abs(odds)


def american_implied_probability(odds: float) -> float:
    """Return the raw implied probability for American odds."""
    _validate_american_odds(odds)
    if odds > 0:
        return 100.0 / (odds + 100.0)
    return abs(odds) / (abs(odds) + 100.0)


def no_vig_probabilities(over_price: float, under_price: float) -> tuple[float, float]:
    """Remove two-way market vig from over and under American prices."""
    over_probability = american_implied_probability(over_price)
    under_probability = american_implied_probability(under_price)
    probability_sum = over_probability + under_probability
    if probability_sum <= 0:
        raise ValueError("Implied probabilities must sum to a positive value.")
    return over_probability / probability_sum, under_probability / probability_sum


def payout_profit_per_unit_staked(american_odds: float) -> float:
    """Return net profit, excluding stake, for one unit staked at American odds."""
    return american_to_decimal(american_odds) - 1.0


def _read_markets(input_path: Path) -> pd.DataFrame:
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path)
    if suffix == ".parquet":
        return pd.read_parquet(input_path)
    raise ValueError(f"Unsupported prop market input format: {input_path.suffix}")


def _normalize_columns(markets: pd.DataFrame) -> pd.DataFrame:
    normalized_lookup = {_normalize_column_name(column): column for column in markets.columns}
    data = pd.DataFrame(index=markets.index)
    for canonical, aliases in ALIASES.items():
        source_column = _first_matching_column(normalized_lookup, aliases)
        if source_column is not None:
            data[canonical] = markets[source_column]
    return data


def _first_matching_column(normalized_lookup: dict[str, str], aliases: Iterable[str]) -> str | None:
    for alias in aliases:
        source_column = normalized_lookup.get(_normalize_column_name(alias))
        if source_column is not None:
            return source_column
    return None


def _normalize_column_name(column: object) -> str:
    return str(column).strip().lower()


def _require_columns(markets: pd.DataFrame, required_columns: tuple[str, ...]) -> None:
    missing = [column for column in required_columns if column not in markets]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Prop market input is missing required columns: {joined}")


def _normalize_stat_types(stat_types: pd.Series) -> pd.Series:
    normalized = stat_types.map(_normalize_stat_type)
    return normalized.map(lambda stat_type: STAT_TYPE_ALIASES.get(stat_type, stat_type))


def _normalize_requested_stat_types(stat_types: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        STAT_TYPE_ALIASES.get(normalized_stat_type, normalized_stat_type)
        for normalized_stat_type in (_normalize_stat_type(stat_type) for stat_type in stat_types)
    )


def _normalize_stat_type(stat_type: object) -> str:
    return str(stat_type).strip().lower().replace(" ", "_")


def _reject_invalid_required_values(markets: pd.DataFrame) -> None:
    for column in ("book", "snapshot_timestamp", "player_name", "stat_type"):
        if markets[column].isna().any():
            raise ValueError(f"Prop market input contains missing {column} values.")

    if markets["line"].isna().any():
        raise ValueError("Prop market input contains missing line values.")

    for column in ("over_price", "under_price"):
        if markets[column].isna().any():
            raise ValueError(f"Prop market input contains missing {column} values.")
        invalid = markets[column].map(_is_invalid_american_odds)
        if invalid.any():
            raise ValueError(f"Prop market input contains invalid {column} values.")


def _is_invalid_american_odds(odds: float) -> bool:
    try:
        _validate_american_odds(float(odds))
    except ValueError:
        return True
    return False


def _validate_american_odds(odds: float) -> None:
    if pd.isna(odds):
        raise ValueError("American odds cannot be missing.")
    if odds == 0 or -100.0 < odds < 100.0:
        raise ValueError("American odds cannot be 0 or between -100 and 100; +100 is valid.")
