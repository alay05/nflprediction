"""Data ingestion, contracts, and curated table builders."""

from nflprediction.data.contracts import (
    GAMES_CONTRACT,
    PLAYER_WEEK_STATS_CONTRACT,
    ROSTERS_CONTRACT,
    TEAM_GAME_STATS_CONTRACT,
    TRAINING_GAMES_CONTRACT,
    DataContract,
)

__all__ = [
    "DataContract",
    "GAMES_CONTRACT",
    "PLAYER_WEEK_STATS_CONTRACT",
    "ROSTERS_CONTRACT",
    "TEAM_GAME_STATS_CONTRACT",
    "TRAINING_GAMES_CONTRACT",
]
