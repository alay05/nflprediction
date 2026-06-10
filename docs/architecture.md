# Prediction Architecture

This repository implements the prediction-only foundation of the NFL roadmap.

## Scope

V1 predicts regular-season home-team win probability. It intentionally excludes odds, betting lines,
staking, bankroll controls, and betting backtests.

## Local Data Contract

Generated data is local and gitignored:

- `data/raw/`: immutable source snapshots.
- `data/processed/`: curated tables and model-ready feature sets.
- `models/`: trained artifacts.
- `reports/`: evaluation outputs.

Committed metadata is small and reproducible:

- `data/manifests/`: lock files describing source snapshots.
- `data/samples/`: tiny fixtures for tests and examples.

## Time Validity

Prediction rows are built at a feature cutoff before kickoff. Feature builders may use prior seasons and
earlier games from the same season, but never same-game or future-game information.

## Recency

Prior seasons are priors, not identity assumptions. Current-season evidence increases as games are
played, while prior-season carryover decays. Roster and quarterback continuity features tell the model how
much to trust prior-season team strength.

