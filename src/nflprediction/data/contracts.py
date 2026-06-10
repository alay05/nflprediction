from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from nflprediction.utils import is_betting_column

FORBIDDEN_BETTING_COLUMNS = frozenset(
    {
        "away_moneyline",
        "away_spread_odds",
        "favorite_id",
        "home_moneyline",
        "home_spread_odds",
        "over_odds",
        "over_under_line",
        "spread",
        "spread_line",
        "total",
        "total_line",
        "under_odds",
    }
)


def betting_columns(columns: pd.Index) -> list[str]:
    """Return columns that expose betting or market information."""
    forbidden: list[str] = []
    for column in columns:
        name = str(column)
        normalized = name.lower()
        if normalized in FORBIDDEN_BETTING_COLUMNS or is_betting_column(normalized):
            forbidden.append(name)
    return sorted(forbidden)


@dataclass(frozen=True)
class DataContract:
    name: str
    required_columns: tuple[str, ...]
    unique_columns: tuple[str, ...] = ()
    nullable_columns: frozenset[str] = field(default_factory=frozenset)

    def validate(self, frame: pd.DataFrame) -> pd.DataFrame:
        forbidden = betting_columns(frame.columns)
        if forbidden:
            joined = ", ".join(forbidden)
            raise ValueError(f"{self.name} contains betting/odds columns: {joined}")

        missing = sorted(set(self.required_columns).difference(frame.columns))
        if missing:
            joined = ", ".join(missing)
            raise ValueError(f"{self.name} is missing required columns: {joined}")

        non_nullable = set(self.required_columns).difference(self.nullable_columns)
        null_columns = sorted(column for column in non_nullable if frame[column].isna().any())
        if null_columns:
            joined = ", ".join(null_columns)
            raise ValueError(f"{self.name} contains null values in required columns: {joined}")

        if self.unique_columns:
            duplicate_mask = frame.duplicated(list(self.unique_columns), keep=False)
            if duplicate_mask.any():
                keys = (
                    frame.loc[duplicate_mask, list(self.unique_columns)]
                    .head(5)
                    .to_dict("records")
                )
                raise ValueError(
                    f"{self.name} contains duplicate keys for {self.unique_columns}: {keys}"
                )

        return frame


GAMES_CONTRACT = DataContract(
    name="games",
    required_columns=(
        "game_id",
        "season",
        "week",
        "game_type",
        "game_date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
    ),
    unique_columns=("game_id",),
    nullable_columns=frozenset({"home_score", "away_score"}),
)


TEAM_GAME_STATS_CONTRACT = DataContract(
    name="team_game_stats",
    required_columns=(
        "game_id",
        "season",
        "week",
        "team",
        "opponent",
        "is_home",
        "points",
        "total_yards",
        "turnovers",
        "offensive_plays",
        "epa_per_play",
        "success_rate",
        "pass_rate",
        "explosive_play_rate",
        "sacks_allowed",
        "scoring_margin",
        "yardage_margin",
        "roster_return_rate",
        "position_group_return_rate",
        "primary_qb_continuity",
        "current_season_qb_stability",
    ),
    unique_columns=("game_id", "team"),
    nullable_columns=frozenset({"points"}),
)


TEAM_CONTINUITY_CONTRACT = DataContract(
    name="team_continuity",
    required_columns=(
        "season",
        "week",
        "team",
        "roster_return_rate",
        "position_group_return_rate",
        "primary_qb_continuity",
        "current_season_qb_stability",
    ),
    unique_columns=("season", "week", "team"),
)


ROSTERS_CONTRACT = DataContract(
    name="rosters",
    required_columns=(
        "season",
        "team",
        "player_id",
        "player_name",
        "position",
    ),
    unique_columns=("season", "team", "player_id"),
)


PLAYER_WEEK_STATS_CONTRACT = DataContract(
    name="player_week_stats",
    required_columns=(
        "season",
        "week",
        "recent_team",
        "player_id",
        "player_name",
        "position",
    ),
    unique_columns=("season", "week", "recent_team", "player_id"),
)


TRAINING_GAMES_CONTRACT = DataContract(
    name="training_games",
    required_columns=(
        "game_id",
        "season",
        "week",
        "game_date",
        "home_team",
        "away_team",
        "home_win",
    ),
    unique_columns=("game_id",),
)
