from __future__ import annotations

from pathlib import Path

from nflprediction.models.train import train_and_evaluate
from nflprediction.paths import ProjectPaths


def replay_predictions(
    paths: ProjectPaths,
    model_name: str,
    start_season: int,
    end_season: int,
) -> Path:
    """Replay deterministic rolling-origin predictions for an existing configuration."""

    return train_and_evaluate(
        paths=paths,
        model_name=model_name,
        start_season=start_season,
        end_season=end_season,
    )
