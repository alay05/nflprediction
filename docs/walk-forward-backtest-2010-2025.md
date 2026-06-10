# Walk-Forward Backtest Checkpoint, 2010-2025

Run date: 2026-06-10

## Change Summary

This checkpoint adds a weekly walk-forward backtesting engine. It replaces the single season-level validation view with a stricter simulation that predicts each validation week using only:

- all completed prior seasons
- earlier completed weeks from the same season

The project remains prediction-only. No odds, lines, staking, bankroll, or betting metrics were added.

## Interface

New CLI command:

```bash
.venv/bin/python -m nflprediction.cli backtest walk-forward --model logistic --start-season 2018 --end-season 2025
.venv/bin/python -m nflprediction.cli backtest walk-forward --model histgb --start-season 2018 --end-season 2025
```

New report outputs:

- `reports/backtests/logistic_weekly_walk_forward_7428c976afd4f75a/`
- `reports/backtests/histgb_weekly_walk_forward_31171a36687a2990/`

Each report writes:

- `predictions.parquet`
- `metrics.json`

Prediction rows include season/week cutoff metadata, training game count, feature snapshot hash, predicted home win probability, and actual result.

## Data Outputs

Current local snapshot:

- `data/raw`: 285M
- `data/processed`: 7.7M
- `reports`: 1.7M

Backtest outputs:

| Model | Predictions | Prediction Columns | Validation Weeks | Features |
| --- | ---: | ---: | ---: | ---: |
| Logistic | 2,119 | 15 | 141 | 223 |
| HistGB | 2,119 | 15 | 141 | 223 |

## Backtest Results

Validation window: 2018-2025 regular season games.

| Checkpoint | Model | Log Loss | Brier | ROC AUC | Accuracy | Calibration Slope |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Season-level continuity | Logistic | 0.642760 | 0.225068 | 0.687565 | 0.634733 | 0.706491 |
| Weekly walk-forward | Logistic | 0.641984 | 0.224671 | 0.689061 | 0.634261 | 0.706569 |
| Season-level continuity | HistGB | 0.669001 | 0.228967 | 0.701944 | 0.650307 | 0.520478 |
| Weekly walk-forward | HistGB | 0.676136 | 0.232510 | 0.692449 | 0.642284 | 0.496983 |

The stricter weekly cutoff slightly improved logistic regression and weakened HistGB. Logistic remains the cleaner baseline for now because it is more stable and better calibrated under the production-like backtest.

## Verification

Commands run:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy src/nflprediction
.venv/bin/python -m nflprediction.cli backtest walk-forward --help
.venv/bin/python -m nflprediction.cli backtest walk-forward --model logistic --start-season 2018 --end-season 2025
.venv/bin/python -m nflprediction.cli backtest walk-forward --model histgb --start-season 2018 --end-season 2025
```

Results:

- `pytest`: 19 passed, 1 environment warning from joblib CPU-count detection.
- `ruff`: all checks passed.
- `mypy`: no issues in 16 source files.
- CLI help displayed the new `backtest walk-forward` command.
- Both real local walk-forward backtests completed.

PyArrow printed sandbox CPU-info warnings while reading parquet files; they did not block the run.

## Next Target

Use the weekly prediction ledger as the main comparison workflow. The next modeling work should focus on why HistGB loses performance under weekly cutoffs and whether additional recency/availability features improve the logistic baseline.
