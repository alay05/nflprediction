# Player Receiving Stats Checkpoint, 2010-2025

Run date: 2026-06-10

## Change Summary

This checkpoint adds the first player-level stat projection workflow. It predicts receiving usage and production for active WR, TE, RB, and FB player-game rows.

The project still does not use prop lines, odds, sportsbook data, EV, staking, or bankroll logic. This step builds stat projections and distribution bands only.

New CLI commands:

```bash
.venv/bin/python -m nflprediction.cli features build-player-receiving
.venv/bin/python -m nflprediction.cli player-stats backtest-receiving --model ridge --start-season 2018 --end-season 2025
.venv/bin/python -m nflprediction.cli player-stats backtest-receiving --model histgb --start-season 2018 --end-season 2025
```

New generated dataset:

- `data/processed/player_receiving_games.parquet`

New report outputs:

- `reports/player_stats/receiving_ridge_5f5862847bce9957/`
- `reports/player_stats/receiving_histgb_ccedbebe06b2907a/`

## Data Outputs

Current local snapshot:

- `data/raw`: 285M
- `data/processed`: 27M
- `reports`: 30M

Player receiving feature table:

| Table | Shape | Seasons | Positions |
| --- | ---: | --- | --- |
| `player_receiving_games.parquet` | 74,694 x 76 | 2010-2025 | WR, RB, TE, FB |

Position row counts:

| Position | Rows |
| --- | ---: |
| WR | 34,115 |
| RB | 20,822 |
| TE | 17,329 |
| FB | 2,428 |

The table has no missing `game_id` values and no numeric feature nulls. Active-pool rows are based only on prior same-season usage or prior-season usage.

## Backtest Results

Validation window: 2018-2025 regular season weeks.
Validation player-game rows: 38,281.
Validation season-weeks: 141.

| Model | Target | MAE | RMSE | R2 | Mean Actual | Mean Predicted | P10-P90 Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | Targets | 1.7415 | 2.3097 | 0.4884 | 3.5234 | 3.6532 | 0.8125 |
| Ridge | Receptions | 1.3469 | 1.8033 | 0.4053 | 2.3710 | 2.3829 | 0.8059 |
| Ridge | Receiving yards | 17.6911 | 24.7805 | 0.3815 | 26.2819 | 26.8863 | 0.8021 |
| HistGB | Targets | 1.7340 | 2.3049 | 0.4905 | 3.5234 | 3.6481 | 0.7994 |
| HistGB | Receptions | 1.3432 | 1.8025 | 0.4058 | 2.3710 | 2.3803 | 0.7936 |
| HistGB | Receiving yards | 17.6844 | 24.7801 | 0.3815 | 26.2819 | 26.8490 | 0.7924 |

Baseline MAE comparisons:

| Target | Last-3 Avg | Season-To-Date Avg | Prior-Season Final-8 Avg | Best Model MAE |
| --- | ---: | ---: | ---: | ---: |
| Targets | 1.8240 | 1.8684 | 2.1548 | 1.7340 |
| Receptions | 1.4300 | 1.4443 | 1.6002 | 1.3432 |
| Receiving yards | 18.8515 | 18.6139 | 19.8541 | 17.6844 |

Both models beat all three naive baselines on all three receiving targets. HistGB is slightly better on point accuracy, while Ridge has slightly better interval coverage.

## Verification

Commands run:

```bash
.venv/bin/python -m pytest tests/test_features_player_receiving.py tests/test_evaluation_player_stats.py
.venv/bin/python -m ruff check src/nflprediction/features/player_receiving.py src/nflprediction/evaluation/player_stats.py tests/test_features_player_receiving.py tests/test_evaluation_player_stats.py
.venv/bin/python -m mypy src/nflprediction/features src/nflprediction/evaluation
.venv/bin/python -m nflprediction.cli features build-player-receiving
.venv/bin/python -m nflprediction.cli player-stats backtest-receiving --model ridge --start-season 2018 --end-season 2025
.venv/bin/python -m nflprediction.cli player-stats backtest-receiving --model histgb --start-season 2018 --end-season 2025
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy src/nflprediction
```

Results:

- `pytest`: 27 passed, 1 environment warning from joblib CPU-count detection.
- `ruff`: all checks passed.
- `mypy`: no issues in 18 source files.
- Both real local receiving-stat backtests completed.

PyArrow printed sandbox CPU-info warnings while reading parquet files; they did not block the run.

## Next Target

The next step is prop-market integration. Add historical receiving prop lines, convert lines and prices into no-vig thresholds, and evaluate whether these stat distributions would have produced positive expected value after vig.
