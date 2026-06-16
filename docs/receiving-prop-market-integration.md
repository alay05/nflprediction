# Receiving Prop Market Integration

Run date: 2026-06-15

## Research Summary

The next commercial test is whether receiving stat projections beat pregame prop markets after vig. The implementation is source-agnostic because historical prop data is usually paid or export-based.

Practical source options:

- The Odds API: supports historical event odds and accepts additional markets, including player props, on paid plans. Its docs state historical additional markets are available after `2023-05-03T05:30:00Z`, with snapshots at 5-minute intervals.
- SportsDataIO: sells betting data and historical odds products, including historical sports data and historical odds/betting lines. Public docs are less direct for player props without account access, so this should be treated as a vendor export/API option.
- OddsJam/OpticOdds or purchased CSV exports: viable if they include pregame timestamps, book, player, stat, line, over price, and under price.

V1 does not fetch paid vendor data automatically. It normalizes CSV or parquet exports into a canonical local table, then evaluates receiving prop edges against existing player stat predictions.

## New Interfaces

Normalize a receiving prop export:

```bash
.venv/bin/python -m nflprediction.cli markets normalize-props \
  --input-path /path/to/receiving-props.csv
```

Evaluate a receiving prediction report against normalized markets:

```bash
.venv/bin/python -m nflprediction.cli markets evaluate-receiving \
  --predictions-report reports/player_stats/receiving_histgb_ccedbebe06b2907a \
  --edge-threshold 0.02
```

Optional book filter:

```bash
.venv/bin/python -m nflprediction.cli markets evaluate-receiving \
  --predictions-report reports/player_stats/receiving_histgb_ccedbebe06b2907a \
  --selected-book draftkings \
  --edge-threshold 0.02
```

## Canonical Market Table

Default normalized output:

- `data/processed/prop_markets.parquet`

Canonical columns:

| Column | Meaning |
| --- | --- |
| `source` | Vendor/export source when available |
| `book` | Sportsbook name/key |
| `snapshot_timestamp` | Pregame market snapshot time |
| `commence_time` | Game start time when available |
| `season`, `week`, `game_id` | Game identifiers |
| `player_id`, `player_name`, `team`, `opponent_team` | Player/team identifiers |
| `stat_type` | `receiving_yards`, `receptions`, or `targets` |
| `line` | Prop line |
| `over_price`, `under_price` | American odds |
| `over_decimal`, `under_decimal` | Decimal odds |
| `over_implied_probability`, `under_implied_probability` | Raw implied probabilities |
| `over_no_vig_probability`, `under_no_vig_probability` | No-vig market probabilities |

Accepted input aliases include `sportsbook`, `bookmaker`, `timestamp`, `player`, `market`, `stat`, `point`, `over_odds`, and `under_odds`.

## Evaluation Behavior

The receiving prop evaluator:

- keeps odds and lines out of all training feature builders
- joins markets to predictions by `game_id + player_id`, then `game_id + player_name`, then `season + week + player_name`
- estimates model over probability from predicted mean and p10/p90 bands
- compares model probability to no-vig market probability
- selects 1-unit bets only when the best side edge is at least `edge_threshold`
- grades overs/unders against actual receiving stats
- writes `picks.parquet` and `metrics.json` under `reports/prop_markets/`

Metrics include candidate count, selected bet count, ROI, total profit, wins, losses, pushes, hit rate, average edge, and breakdowns by stat type, book, and season.

## Verification

Commands run:

```bash
.venv/bin/python -m pytest tests/test_market_props.py tests/test_evaluation_prop_markets.py
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy src/nflprediction
.venv/bin/python -m nflprediction.cli markets --help
.venv/bin/python -m pytest
```

Results:

- Focused market tests: 10 passed.
- Full test suite: 37 passed, 1 environment warning from joblib CPU-count detection.
- `ruff`: all checks passed.
- `mypy`: no issues in 21 source files.
- Synthetic CLI normalize/evaluate smoke test passed.

## Next Manual Input Needed

To run a real profitability test, provide a pregame receiving prop export with at least:

- book
- snapshot timestamp
- player name
- stat type
- line
- over price
- under price

Preferred additional fields:

- game id
- player id
- season
- week
- team
- opponent team
- commence time

Use pregame-only snapshots. For the first backtest, prefer one sportsbook and one snapshot rule, such as latest available line before kickoff or a fixed cutoff like 60 minutes before kickoff.
