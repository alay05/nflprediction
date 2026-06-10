from __future__ import annotations

import pandas as pd
import pytest

from nflprediction.data.contracts import GAMES_CONTRACT


def test_games_contract_rejects_betting_columns() -> None:
    frame = pd.DataFrame(
        {
            "game_id": ["2024_01_BAL_KC"],
            "season": [2024],
            "week": [1],
            "game_type": ["REG"],
            "game_date": ["2024-09-05"],
            "home_team": ["KC"],
            "away_team": ["BAL"],
            "home_score": [27],
            "away_score": [20],
            "spread_line": [-3.0],
        }
    )

    with pytest.raises(ValueError, match="betting/odds"):
        GAMES_CONTRACT.validate(frame)


def test_games_contract_rejects_duplicate_game_keys() -> None:
    frame = pd.DataFrame(
        {
            "game_id": ["2024_01_BAL_KC", "2024_01_BAL_KC"],
            "season": [2024, 2024],
            "week": [1, 1],
            "game_type": ["REG", "REG"],
            "game_date": ["2024-09-05", "2024-09-05"],
            "home_team": ["KC", "KC"],
            "away_team": ["BAL", "BAL"],
            "home_score": [27, 27],
            "away_score": [20, 20],
        }
    )

    with pytest.raises(ValueError, match="duplicate keys"):
        GAMES_CONTRACT.validate(frame)
