# Enriched Team Stats Run: 2010-2025 Snapshot

Run date: 2026-06-10

## Change Summary

The curated `team_game_stats` table now includes richer PBP-derived team-game metrics:

- offensive plays
- total EPA and EPA/play
- success rate
- pass rate
- explosive-play rate
- sacks allowed
- opponent points, yards, and EPA
- scoring, yardage, and EPA margins

The feature builder then produced rolling 3/5/8-game, exponentially weighted, prior-season final-8, and
home-away differential features from those new columns.

## Data Outputs

- `team_game_stats.parquet`: 8,350 rows, 22 columns
- `training_games.parquet`: 4,162 rows, 267 columns
- Validation seasons: `2018-2025`
- Validation games: 2,119
- Processed data size after this run: `6.6M`

Generated raw, processed, and report artifacts remain local and gitignored.

## Model Comparison

| Feature Set | Model | Features | Log Loss | Brier | ROC AUC | Accuracy | Calibration Slope |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Basic stats | Logistic regression | 55 | 0.6497 | 0.2282 | 0.6708 | 0.6267 | 0.9488 |
| Basic stats | HistGradientBoosting | 55 | 0.6937 | 0.2438 | 0.6475 | 0.6130 | 0.4639 |
| Enriched stats | Logistic regression | 175 | 0.6475 | 0.2272 | 0.6756 | 0.6338 | 0.7584 |
| Enriched stats | HistGradientBoosting | 175 | 0.6831 | 0.2365 | 0.6760 | 0.6399 | 0.4860 |

## Interpretation

The enriched stats helped the logistic baseline: log loss, Brier score, AUC, and accuracy all improved.
Calibration slope got worse, so the next modeling work should improve calibration and feature discipline
rather than add more model complexity.

HistGradientBoosting improved materially versus its basic-feature run, but it still trails logistic on log
loss, Brier score, and calibration. Logistic remains the production baseline to beat.

## Next Target

Add real continuity features from rosters and player-week stats:

- roster return rate by team and season
- position-group return rates
- primary-QB continuity from prior-season passing attempts
- current-season QB stability using only games already played

Then rerun the same rolling-origin evaluation and compare against the enriched logistic baseline above.

