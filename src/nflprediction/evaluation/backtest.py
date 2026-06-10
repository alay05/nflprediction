from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nflprediction.models.train import (
    MODEL_VERSION,
    _build_model,
    _coerce_target,
    _feature_columns,
    _metrics,
    _normalize_model_name,
    _target_column,
    _validate_input_frame,
)
from nflprediction.paths import ProjectPaths
from nflprediction.utils import dataframe_fingerprint, sha256_file, stable_json_hash, write_json

MODE = "weekly_walk_forward"
REQUIRED_COLUMNS = ("game_id", "season", "week", "home_team", "away_team")


@dataclass(frozen=True)
class BacktestConfig:
    model_name: str
    start_season: int
    end_season: int
    target_column: str
    feature_columns: tuple[str, ...]
    data_hash: str
    mode: str = MODE

    def run_id(self) -> str:
        payload = {
            "model_name": self.model_name,
            "mode": self.mode,
            "start_season": self.start_season,
            "end_season": self.end_season,
            "target_column": self.target_column,
            "feature_columns": self.feature_columns,
            "data_hash": self.data_hash,
        }
        return f"{self.model_name}_{self.mode}_{stable_json_hash(payload)[:16]}"


def run_walk_forward_backtest(
    paths: ProjectPaths,
    model_name: str,
    start_season: int = 2018,
    end_season: int = 2025,
) -> Path:
    """Run weekly walk-forward validation and write prediction-only reports."""

    if end_season < start_season:
        raise ValueError("end_season must be >= start_season")

    training_path = paths.processed / "training_games.parquet"
    if not training_path.exists():
        raise FileNotFoundError(f"Missing training data: {training_path}")

    frame = pd.read_parquet(training_path)
    _validate_backtest_frame(frame)
    target_column = _target_column(frame)
    feature_columns = _feature_columns(frame, target_column)
    if not feature_columns:
        raise ValueError("No usable numeric feature columns found in training_games.parquet")

    config = BacktestConfig(
        model_name=_normalize_model_name(model_name),
        start_season=int(start_season),
        end_season=int(end_season),
        target_column=target_column,
        feature_columns=tuple(feature_columns),
        data_hash=sha256_file(training_path),
    )

    predictions = _weekly_walk_forward_predictions(frame, config)
    report_dir = paths.reports / "backtests" / config.run_id()
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(report_dir / "predictions.parquet", index=False)
    write_json(report_dir / "metrics.json", _metrics_report(predictions, config))
    return report_dir


def _validate_backtest_frame(frame: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"training_games.parquet is missing required columns: {missing}")
    _validate_input_frame(frame)


def _weekly_walk_forward_predictions(frame: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    predictions: list[pd.DataFrame] = []

    for validation_season in range(config.start_season, config.end_season + 1):
        season_frame = frame.loc[frame["season"].eq(validation_season)]
        for validation_week in _validation_weeks(season_frame):
            validate = season_frame.loc[season_frame["week"].eq(validation_week)].copy()
            if validate.empty:
                continue

            train = frame.loc[
                frame["season"].lt(validation_season)
                | (
                    frame["season"].eq(validation_season)
                    & frame["week"].lt(validation_week)
                )
            ].copy()
            if train.empty:
                raise ValueError(
                    "Cannot validate "
                    f"season {validation_season}, week {validation_week}: "
                    "no prior games are available for training"
                )

            predictions.append(
                _fit_and_predict_week(
                    train=train,
                    validate=validate,
                    config=config,
                    validation_season=validation_season,
                    validation_week=validation_week,
                )
            )

    if not predictions:
        raise ValueError("No validation weeks with games were found for the requested range")

    combined = pd.concat(predictions, ignore_index=True)
    return _sort_predictions(combined)


def _validation_weeks(frame: pd.DataFrame) -> list[int]:
    weeks = pd.to_numeric(frame["week"], errors="raise").dropna().unique()
    return [int(week) for week in sorted(weeks)]


def _fit_and_predict_week(
    train: pd.DataFrame,
    validate: pd.DataFrame,
    config: BacktestConfig,
    validation_season: int,
    validation_week: int,
) -> pd.DataFrame:
    model = _build_model(config.model_name)
    feature_columns = list(config.feature_columns)
    x_train = train.loc[:, feature_columns]
    y_train = _coerce_target(train[config.target_column])
    x_validate = validate.loc[:, feature_columns]
    y_validate = _coerce_target(validate[config.target_column])

    model.fit(x_train, y_train)
    probabilities = np.asarray(model.predict_proba(x_validate), dtype=float)[:, 1]
    probabilities = np.clip(probabilities, 0.0, 1.0)

    training_seasons = sorted(int(season) for season in train["season"].unique())
    return _prediction_frame(
        validate=validate,
        probabilities=probabilities,
        actual=y_validate,
        config=config,
        validation_season=validation_season,
        validation_week=validation_week,
        training_start_season=training_seasons[0],
        training_end_season=training_seasons[-1],
        training_game_count=len(train),
    )


def _prediction_frame(
    validate: pd.DataFrame,
    probabilities: np.ndarray[Any, Any],
    actual: pd.Series,
    config: BacktestConfig,
    validation_season: int,
    validation_week: int,
    training_start_season: int,
    training_end_season: int,
    training_game_count: int,
) -> pd.DataFrame:
    features = validate.loc[:, list(config.feature_columns)].reset_index(drop=True)
    feature_hashes = [
        dataframe_fingerprint(features.iloc[[index]]) for index in range(len(features))
    ]
    return pd.DataFrame(
        {
            "game_id": validate["game_id"].astype(str).to_numpy(),
            "season": validate["season"].astype(int).to_numpy(),
            "week": validate["week"].astype(int).to_numpy(),
            "home_team": validate["home_team"].astype(str).to_numpy(),
            "away_team": validate["away_team"].astype(str).to_numpy(),
            "validation_season": int(validation_season),
            "validation_week": int(validation_week),
            "model_name": config.model_name,
            "model_version": MODEL_VERSION,
            "training_start_season": int(training_start_season),
            "training_end_season": int(training_end_season),
            "training_game_count": int(training_game_count),
            "feature_snapshot_hash": feature_hashes,
            "predicted_home_win_probability": probabilities.astype(float),
            "actual_home_win": actual.astype(int).to_numpy(),
        }
    )


def _metrics_report(predictions: pd.DataFrame, config: BacktestConfig) -> dict[str, Any]:
    return {
        "run_id": config.run_id(),
        "model_name": config.model_name,
        "model_version": MODEL_VERSION,
        "start_season": config.start_season,
        "end_season": config.end_season,
        "target_column": config.target_column,
        "feature_columns": list(config.feature_columns),
        "feature_count": len(config.feature_columns),
        "data_hash": config.data_hash,
        "prediction_count": int(len(predictions)),
        "mode": config.mode,
        "overall": _metrics(
            predictions["actual_home_win"],
            predictions["predicted_home_win_probability"],
        ),
        "by_season": _grouped_metrics(predictions, ["validation_season"]),
        "by_season_week": _grouped_metrics(predictions, ["validation_season", "validation_week"]),
    }


def _grouped_metrics(predictions: pd.DataFrame, group_columns: list[str]) -> list[dict[str, Any]]:
    grouped: list[dict[str, Any]] = []
    for keys, group in predictions.groupby(group_columns, sort=True):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        metrics = _metrics(
            group["actual_home_win"],
            group["predicted_home_win_probability"],
        )
        metrics.update(
            {
                str(column): int(value)
                for column, value in zip(group_columns, key_values, strict=True)
            }
        )
        metrics["prediction_count"] = int(len(group))
        if "validation_week" in group_columns:
            metrics["training_start_season"] = int(group["training_start_season"].iloc[0])
            metrics["training_end_season"] = int(group["training_end_season"].iloc[0])
            metrics["training_game_count"] = int(group["training_game_count"].iloc[0])
        grouped.append(metrics)
    return grouped


def _sort_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    return predictions.sort_values(["season", "week", "game_id"], kind="mergesort").reset_index(
        drop=True
    )
