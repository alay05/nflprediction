from __future__ import annotations

import json

import pandas as pd
import pytest

from nflprediction.models.train import train_and_evaluate
from nflprediction.paths import project_paths


def _write_training_games(root, frame: pd.DataFrame) -> None:
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(processed / "training_games.parquet", index=False)


def _training_frame() -> pd.DataFrame:
    rows = []
    for season in (2020, 2021, 2022):
        for index in range(6):
            rows.append(
                {
                    "game_id": f"{season}_{index}",
                    "season": season,
                    "game_date": pd.Timestamp(f"{season}-09-{index + 1:02d}"),
                    "home_team": "AAA",
                    "away_team": "BBB",
                    "rating_diff": float(index - 2),
                    "rest_diff": float((index % 3) - 1),
                    "home_win": int(index >= 3),
                }
            )
    return pd.DataFrame(rows)


def test_rolling_origin_training_uses_only_prior_seasons(tmp_path) -> None:
    _write_training_games(tmp_path, _training_frame())

    report = train_and_evaluate(
        paths=project_paths(tmp_path),
        model_name="logistic",
        start_season=2021,
        end_season=2022,
    )

    predictions = pd.read_parquet(report / "predictions.parquet")
    training_end_by_season = {
        season: values.tolist()
        for season, values in predictions.groupby("validation_season")[
            "training_end_season"
        ].unique().items()
    }
    assert training_end_by_season == {2021: [2020], 2022: [2021]}
    assert set(predictions.loc[predictions["validation_season"] == 2021, "training_seasons"]) == {
        "2020"
    }
    assert set(predictions.loc[predictions["validation_season"] == 2022, "training_seasons"]) == {
        "2020,2021"
    }

    metrics = json.loads((report / "metrics.json").read_text())
    assert metrics["model_name"] == "logistic"
    assert metrics["prediction_count"] == 12
    assert metrics["feature_columns"] == ["rating_diff", "rest_diff"]


def test_betting_columns_raise_validation_error(tmp_path) -> None:
    frame = _training_frame()
    frame["home_moneyline"] = -140
    _write_training_games(tmp_path, frame)

    with pytest.raises(ValueError, match="Betting/odds columns"):
        train_and_evaluate(
            paths=project_paths(tmp_path),
            model_name="logistic",
            start_season=2021,
            end_season=2021,
        )
