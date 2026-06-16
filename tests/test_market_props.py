from __future__ import annotations

import pandas as pd
import pytest

from nflprediction.market.props import (
    american_implied_probability,
    no_vig_probabilities,
    normalize_prop_markets,
    payout_profit_per_unit_staked,
)
from nflprediction.paths import project_paths


def test_normalize_prop_markets_canonicalizes_receiving_markets(tmp_path) -> None:
    raw_markets = pd.DataFrame(
        [
            _raw_market_row("Alpha Receiver", "rec yards", 52.5, -110, -110),
            _raw_market_row("Beta Receiver", "player receptions", 4.5, +120, -145),
            _raw_market_row("Gamma Receiver", "player targets", 6.5, -105, -115),
            _raw_market_row("Delta QB", "passing yards", 245.5, -110, -110),
        ]
    )
    market_path = tmp_path / "prop_markets.csv"
    raw_markets.to_csv(market_path, index=False)

    output_path = normalize_prop_markets(
        paths=project_paths(tmp_path),
        input_path=market_path,
    )
    normalized = pd.read_parquet(output_path)

    expected_columns = {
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
    }
    assert expected_columns.issubset(normalized.columns)
    assert set(normalized["stat_type"]) == {
        "receiving_yards",
        "receptions",
        "targets",
    }
    assert "passing_yards" not in set(normalized["stat_type"])
    assert set(normalized["player_name"]) == {
        "Alpha Receiver",
        "Beta Receiver",
        "Gamma Receiver",
    }
    no_vig_sums = normalized["over_no_vig_probability"] + normalized[
        "under_no_vig_probability"
    ]
    assert no_vig_sums.tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_no_vig_probabilities_sum_to_one() -> None:
    over_probability, under_probability = no_vig_probabilities(-115, -105)

    assert over_probability + under_probability == pytest.approx(1.0)
    assert 0.0 < over_probability < 1.0
    assert 0.0 < under_probability < 1.0


@pytest.mark.parametrize("odds", [0, +50, -50])
def test_invalid_american_odds_raise_value_error(odds: int) -> None:
    with pytest.raises(ValueError):
        american_implied_probability(odds)

    with pytest.raises(ValueError):
        payout_profit_per_unit_staked(odds)


def test_american_odds_utilities_use_unit_stake_profit() -> None:
    assert american_implied_probability(-110) == pytest.approx(110 / 210)
    assert american_implied_probability(+120) == pytest.approx(100 / 220)
    assert payout_profit_per_unit_staked(-110) == pytest.approx(100 / 110)
    assert payout_profit_per_unit_staked(+120) == pytest.approx(1.2)


def _raw_market_row(
    player: str,
    market: str,
    point: float,
    over_odds: int,
    under_odds: int,
) -> dict[str, object]:
    return {
        "sportsbook": "draftkings",
        "timestamp": "2025-09-07T12:00:00Z",
        "season": 2025,
        "week": 1,
        "game_id": "2025_01_ARI_BUF",
        "player_id": f"player-{player.split()[0].lower()}",
        "player": player,
        "team": "ARI",
        "opponent_team": "BUF",
        "market": market,
        "point": point,
        "over_odds": over_odds,
        "under_odds": under_odds,
    }
