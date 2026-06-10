from __future__ import annotations

import pandas as pd
from pandas.testing import assert_frame_equal

from nflprediction.evaluation.replay import replay_predictions
from nflprediction.models.train import train_and_evaluate
from nflprediction.paths import project_paths


def _write_training_games(root, frame: pd.DataFrame) -> None:
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(processed / "training_games.parquet", index=False)


def _training_frame() -> pd.DataFrame:
    rows = []
    for season in (2019, 2020, 2021):
        for index in range(8):
            rows.append(
                {
                    "game_id": f"{season}_{index}",
                    "season": season,
                    "game_date": pd.Timestamp(f"{season}-10-{index + 1:02d}"),
                    "venue": "home",
                    "rating_diff": float(index - 3),
                    "pace_diff": float(index % 4),
                    "home_win": int(index in {3, 4, 5, 6}),
                }
            )
    return pd.DataFrame(rows)


def test_replay_predictions_is_deterministic_for_same_input_and_config(tmp_path) -> None:
    _write_training_games(tmp_path, _training_frame())
    paths = project_paths(tmp_path)

    trained_report = train_and_evaluate(
        paths=paths,
        model_name="histgb",
        start_season=2020,
        end_season=2021,
    )
    replayed_report = replay_predictions(
        paths=paths,
        model_name="histgb",
        start_season=2020,
        end_season=2021,
    )

    assert replayed_report == trained_report
    trained_predictions = pd.read_parquet(trained_report / "predictions.parquet")
    replayed_predictions = pd.read_parquet(replayed_report / "predictions.parquet")
    assert_frame_equal(replayed_predictions, trained_predictions)
