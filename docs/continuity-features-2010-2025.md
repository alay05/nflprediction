# Continuity Features Checkpoint, 2010-2025

Run date: 2026-06-10

## Change Summary

This checkpoint adds real team continuity features from local nflverse roster and player-week data. The curated pipeline now writes a `team_continuity` table and joins those fields into `team_game_stats` before feature generation.

Added continuity fields:

- `roster_return_rate`: current roster overlap with the previous season roster.
- `position_group_return_rate`: average overlap across core position groups.
- `primary_qb_continuity`: whether the prior season primary QB appears on the current roster.
- `current_season_qb_stability`: leading QB share of prior current-season pass attempts through the previous week.

The QB stability feature uses only prior weeks in the same season, so it is time-valid for prediction.

## Data Outputs

Current local snapshot:

- `data/raw`: 285M
- `data/processed`: 7.7M
- `reports`: 1.2M

Processed tables:

| Table | Shape |
| --- | ---: |
| `team_continuity.parquet` | 8,350 x 7 |
| `team_game_stats.parquet` | 8,350 x 26 |
| `training_games.parquet` | 4,162 x 327 |

Continuity feature summary:

| Feature | Mean | Min | Max |
| --- | ---: | ---: | ---: |
| `roster_return_rate` | 0.427956 | 0.000000 | 1.000000 |
| `position_group_return_rate` | 0.523711 | 0.000000 | 1.000000 |
| `primary_qb_continuity` | 0.554970 | 0.000000 | 1.000000 |
| `current_season_qb_stability` | 0.836334 | 0.000000 | 1.000000 |

## Backtest Comparison

Validation window: 2018-2025 regular season games.
Validation games: 2,119.

| Checkpoint | Model | Features | Log Loss | Brier | ROC AUC | Accuracy | Calibration Slope |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Enriched team stats | Logistic | 175 | 0.647517 | 0.227211 | 0.675562 | 0.633790 | 0.758353 |
| Enriched team stats | HistGB | 175 | 0.683114 | 0.236510 | 0.675983 | 0.639924 | 0.485986 |
| Continuity features | Logistic | 223 | 0.642760 | 0.225068 | 0.687565 | 0.634733 | 0.706491 |
| Continuity features | HistGB | 223 | 0.669001 | 0.228967 | 0.701944 | 0.650307 | 0.520478 |

The continuity features improved both model families on this validation split. Logistic remains better calibrated overall, while HistGB gained the most discrimination.

## Verification

Commands run:

```bash
.venv/bin/python -m pytest tests/test_data_curate.py tests/test_data_contracts.py
.venv/bin/python -m ruff check src/nflprediction/data tests/test_data_*.py
.venv/bin/python -m mypy src/nflprediction/data
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy src/nflprediction
.venv/bin/python -m nflprediction.cli data build-curated
.venv/bin/python -m nflprediction.cli features build --target home_win
.venv/bin/python -m nflprediction.cli models train --model logistic --start-season 2018 --end-season 2025
.venv/bin/python -m nflprediction.cli models train --model histgb --start-season 2018 --end-season 2025
```

All checks passed. PyArrow printed sandbox CPU-info warnings while reading parquet files; they did not block the run.

## Next Target

The next useful step is a real walk-forward backtesting engine that records predictions by training cutoff, season, week, model, and feature snapshot. That should replace the current single validation-window training command as the main way to compare feature sets.
