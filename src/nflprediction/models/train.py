from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nflprediction import __version__
from nflprediction.paths import ProjectPaths
from nflprediction.utils import (
    dataframe_fingerprint,
    ensure_no_betting_columns,
    sha256_file,
    stable_json_hash,
    write_json,
)

MODEL_VERSION = __version__
TARGET_CANDIDATES = ("home_win", "target")
REQUIRED_COLUMNS = ("game_id", "season")
NON_FEATURE_EXACT = {
    "season",
    "home_win",
    "target",
    "winner",
    "home_winner",
    "away_winner",
    "game_result",
    "result",
    "home_result",
    "away_result",
    "home_score",
    "away_score",
    "home_points",
    "away_points",
    "final_home_score",
    "final_away_score",
    "final_score",
    "score",
    "margin",
    "home_margin",
    "point_diff",
    "point_differential",
}
NON_FEATURE_FRAGMENTS = (
    "date",
    "datetime",
    "kickoff",
    "final",
    "score",
    "result",
    "winner",
    "margin",
)


@dataclass(frozen=True)
class EvaluationConfig:
    model_name: str
    start_season: int
    end_season: int
    target_column: str
    feature_columns: tuple[str, ...]
    data_hash: str

    def run_id(self) -> str:
        return f"{self.model_name}_{stable_json_hash(self.__dict__)[:16]}"


def train_and_evaluate(
    paths: ProjectPaths,
    model_name: str,
    start_season: int,
    end_season: int,
) -> Path:
    """Train rolling-origin models and write deterministic evaluation reports."""

    if end_season < start_season:
        raise ValueError("end_season must be >= start_season")

    training_path = paths.processed / "training_games.parquet"
    if not training_path.exists():
        raise FileNotFoundError(f"Missing training data: {training_path}")

    frame = pd.read_parquet(training_path)
    _validate_input_frame(frame)
    target_column = _target_column(frame)
    feature_columns = _feature_columns(frame, target_column)
    if not feature_columns:
        raise ValueError("No usable numeric feature columns found in training_games.parquet")

    config = EvaluationConfig(
        model_name=_normalize_model_name(model_name),
        start_season=int(start_season),
        end_season=int(end_season),
        target_column=target_column,
        feature_columns=tuple(feature_columns),
        data_hash=sha256_file(training_path),
    )
    predictions, fold_metrics = _rolling_origin_predictions(frame, config)
    overall_metrics = _metrics(
        predictions["actual_home_win"],
        predictions["predicted_home_win_probability"],
    )

    report_dir = paths.reports / "evaluations" / config.run_id()
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = report_dir / "predictions.parquet"
    metrics_path = report_dir / "metrics.json"

    predictions.to_parquet(predictions_path, index=False)
    write_json(
        metrics_path,
        {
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
            "overall": overall_metrics,
            "by_season": fold_metrics,
        },
    )
    return report_dir


def _validate_input_frame(frame: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"training_games.parquet is missing required columns: {missing}")
    ensure_no_betting_columns(frame.columns)
    if not any(column in frame.columns for column in TARGET_CANDIDATES):
        raise ValueError(
            "training_games.parquet must include one target column: "
            f"{', '.join(TARGET_CANDIDATES)}"
        )


def _target_column(frame: pd.DataFrame) -> str:
    for candidate in TARGET_CANDIDATES:
        if candidate in frame.columns:
            return candidate
    raise ValueError("No target column found")


def _feature_columns(frame: pd.DataFrame, target_column: str) -> list[str]:
    columns: list[str] = []
    for column in frame.columns:
        column_text = str(column)
        lowered = column_text.lower()
        if column_text == target_column:
            continue
        if lowered in NON_FEATURE_EXACT:
            continue
        if lowered == "id" or lowered.endswith("_id") or lowered.endswith("id"):
            continue
        if any(fragment in lowered for fragment in NON_FEATURE_FRAGMENTS):
            continue
        dtype = frame[column].dtype
        if pd.api.types.is_datetime64_any_dtype(dtype):
            continue
        if not pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            continue
        columns.append(column_text)
    return columns


def _normalize_model_name(model_name: str) -> str:
    normalized = model_name.strip().lower()
    if normalized not in {"logistic", "histgb"}:
        raise ValueError("model_name must be 'logistic' or 'histgb'")
    return normalized


def _build_model(model_name: str) -> Pipeline | HistGradientBoostingClassifier:
    if model_name == "logistic":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, solver="lbfgs", random_state=0),
                ),
            ]
        )
    if model_name == "histgb":
        return HistGradientBoostingClassifier(random_state=0)
    raise ValueError("model_name must be 'logistic' or 'histgb'")


def _rolling_origin_predictions(
    frame: pd.DataFrame,
    config: EvaluationConfig,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    predictions: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []

    for validation_season in range(config.start_season, config.end_season + 1):
        train = frame.loc[frame["season"] < validation_season].copy()
        validate = frame.loc[frame["season"] == validation_season].copy()
        if validate.empty:
            continue
        if train.empty:
            raise ValueError(
                f"Cannot validate season {validation_season}: no prior seasons are available"
            )

        training_seasons = tuple(int(season) for season in sorted(train["season"].unique()))
        model = _build_model(config.model_name)
        x_train = train.loc[:, list(config.feature_columns)]
        y_train = _coerce_target(train[config.target_column])
        x_validate = validate.loc[:, list(config.feature_columns)]
        y_validate = _coerce_target(validate[config.target_column])

        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_validate)[:, 1]
        probabilities = np.clip(probabilities, 0.0, 1.0)

        fold_predictions = _prediction_frame(
            validate=validate,
            probabilities=probabilities,
            actual=y_validate,
            config=config,
            validation_season=validation_season,
            training_seasons=training_seasons,
        )
        predictions.append(fold_predictions)

        metrics = _metrics(y_validate, probabilities)
        metrics.update(
            {
                "validation_season": int(validation_season),
                "training_start_season": int(training_seasons[0]),
                "training_end_season": int(training_seasons[-1]),
                "training_seasons": [int(season) for season in training_seasons],
                "prediction_count": int(len(fold_predictions)),
            }
        )
        fold_metrics.append(metrics)

    if not predictions:
        raise ValueError("No validation seasons with games were found for the requested range")

    combined = pd.concat(predictions, ignore_index=True)
    return _sort_predictions(combined), fold_metrics


def _prediction_frame(
    validate: pd.DataFrame,
    probabilities: np.ndarray,
    actual: pd.Series,
    config: EvaluationConfig,
    validation_season: int,
    training_seasons: tuple[int, ...],
) -> pd.DataFrame:
    features = validate.loc[:, list(config.feature_columns)].reset_index(drop=True)
    feature_hashes = [
        dataframe_fingerprint(features.iloc[[index]]) for index in range(len(features))
    ]
    training_seasons_text = ",".join(str(season) for season in training_seasons)
    return pd.DataFrame(
        {
            "game_id": validate["game_id"].astype(str).to_numpy(),
            "season": validate["season"].astype(int).to_numpy(),
            "validation_season": int(validation_season),
            "model_name": config.model_name,
            "model_version": MODEL_VERSION,
            "training_start_season": int(training_seasons[0]),
            "training_end_season": int(training_seasons[-1]),
            "training_seasons": training_seasons_text,
            "feature_snapshot_hash": feature_hashes,
            "predicted_home_win_probability": probabilities.astype(float),
            "actual_home_win": actual.astype(int).to_numpy(),
        }
    )


def _coerce_target(series: pd.Series) -> pd.Series:
    if series.isna().any():
        raise ValueError("Target column contains missing values")
    values = series.astype(int)
    invalid = sorted(set(values.unique()) - {0, 1})
    if invalid:
        raise ValueError(f"Target column must contain only 0/1 values, found: {invalid}")
    return values


def _metrics(
    actual: pd.Series | np.ndarray,
    probabilities: pd.Series | np.ndarray,
) -> dict[str, Any]:
    y_true = np.asarray(actual, dtype=int)
    y_prob = np.asarray(probabilities, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)
    metrics: dict[str, Any] = {
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "roc_auc": None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "calibration_slope": None,
        "calibration_intercept": None,
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        calibration = _calibration(y_true, y_prob)
        metrics["calibration_slope"] = calibration["slope"]
        metrics["calibration_intercept"] = calibration["intercept"]
    return metrics


def _calibration(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float | None]:
    clipped = np.clip(y_prob.astype(float), 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))
    if len(np.unique(np.round(logits, 12))) < 2:
        return {"slope": None, "intercept": None}
    try:
        model = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
        model.fit(logits.reshape(-1, 1), y_true)
    except ValueError:
        return {"slope": None, "intercept": None}
    slope = float(model.coef_[0][0])
    intercept = float(model.intercept_[0])
    if math.isfinite(slope) and math.isfinite(intercept):
        return {"slope": slope, "intercept": intercept}
    return {"slope": None, "intercept": None}


def _sort_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    return predictions.sort_values(["season", "game_id"], kind="mergesort").reset_index(drop=True)
