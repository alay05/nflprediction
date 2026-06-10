# NFL Prediction

Local-first NFL prediction modeling foundation.

The v1 scope is prediction only:

- Predict regular-season home-team win probability.
- Use historical nflverse core data stored locally in `data/`.
- Build time-valid, recency-aware pregame features.
- Evaluate with rolling-origin season validation.
- Exclude odds, betting lines, bankroll logic, and betting backtests.

## Quick Start

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,data]"
pytest
```

`uv` can also be used when installed:

```bash
uv venv
uv pip install -e ".[dev,data]"
uv run pytest
```

## Data Flow

1. `nflpred data fetch --seasons 2010:2025`
2. `nflpred data build-curated`
3. `nflpred features build --target home_win`
4. `nflpred models train --model logistic`
5. `nflpred evaluate --model logistic --start-season 2018 --end-season 2025`

Full datasets, model artifacts, and reports are generated locally and ignored by git. Manifests,
schemas, sample fixtures, and source code are committed.
