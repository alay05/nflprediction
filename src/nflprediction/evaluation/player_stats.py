from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nflprediction.models.train import MODEL_VERSION
from nflprediction.paths import ProjectPaths
from nflprediction.utils import (
    dataframe_fingerprint,
    ensure_no_betting_columns,
    is_betting_column,
    sha256_file,
    stable_json_hash,
    write_json,
)

MODE = "receiving_weekly_walk_forward"
DATASET_NAME = "player_receiving_games.parquet"
REQUIRED_ID_COLUMNS = (
    "game_id",
    "season",
    "week",
    "player_id",
    "player_display_name",
    "position",
    "team",
    "opponent_team",
)
TARGET_COLUMNS = ("targets", "receptions", "receiving_yards")
NON_FEATURE_EXACT = frozenset(
    {
        *REQUIRED_ID_COLUMNS,
        *TARGET_COLUMNS,
        "id",
        "game_date",
        "date",
        "datetime",
        "kickoff",
        "actual_targets",
        "actual_receptions",
        "actual_receiving_yards",
        "predicted_targets",
        "predicted_receptions",
        "predicted_receiving_yards",
        "result",
        "game_result",
        "final_score",
        "score",
        "home_score",
        "away_score",
        "margin",
        "point_diff",
        "point_differential",
    }
)
NON_FEATURE_FRAGMENTS = (
    "date",
    "datetime",
    "kickoff",
    "result",
    "final",
    "score",
    "winner",
    "margin",
)
BASELINE_NAMES = (
    "last3_average",
    "season_to_date_average",
    "prior_season_final8_average",
)
TARGET_ALIASES = {
    "targets": ("targets", "target"),
    "receptions": ("receptions",),
    "receiving_yards": ("receiving_yards", "rec_yards"),
}


@dataclass(frozen=True)
class TargetSpec:
    name: str
    predicted_column: str
    actual_column: str


@dataclass(frozen=True)
class ReceivingStatsBacktestConfig:
    model_name: str
    start_season: int
    end_season: int
    feature_columns: tuple[str, ...]
    data_hash: str
    mode: str = MODE

    def run_id(self) -> str:
        payload = {
            "mode": self.mode,
            "model_name": self.model_name,
            "start_season": self.start_season,
            "end_season": self.end_season,
            "feature_columns": self.feature_columns,
            "data_hash": self.data_hash,
        }
        return stable_json_hash(payload)[:16]

    def report_name(self) -> str:
        return f"receiving_{self.model_name}_{self.run_id()}"


TARGET_SPECS = (
    TargetSpec("targets", "predicted_targets", "actual_targets"),
    TargetSpec("receptions", "predicted_receptions", "actual_receptions"),
    TargetSpec("receiving_yards", "predicted_receiving_yards", "actual_receiving_yards"),
)


def run_receiving_stats_backtest(
    paths: ProjectPaths,
    model_name: str = "ridge",
    start_season: int = 2018,
    end_season: int = 2025,
) -> Path:
    """Run player receiving stat weekly walk-forward validation reports."""

    if end_season < start_season:
        raise ValueError("end_season must be >= start_season")

    data_path = paths.processed / DATASET_NAME
    if not data_path.exists():
        raise FileNotFoundError(f"Missing player receiving data: {data_path}")

    frame = pd.read_parquet(data_path)
    _validate_receiving_frame(frame)
    feature_columns = _feature_columns(frame)
    if not feature_columns:
        raise ValueError(f"No usable numeric feature columns found in {DATASET_NAME}")

    config = ReceivingStatsBacktestConfig(
        model_name=_normalize_model_name(model_name),
        start_season=int(start_season),
        end_season=int(end_season),
        feature_columns=tuple(feature_columns),
        data_hash=sha256_file(data_path),
    )

    predictions = _weekly_walk_forward_predictions(frame, config)
    report_dir = paths.reports / "player_stats" / config.report_name()
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(report_dir / "predictions.parquet", index=False)
    write_json(report_dir / "metrics.json", _metrics_report(predictions, config))
    return report_dir


def _validate_receiving_frame(frame: pd.DataFrame) -> None:
    missing_id = [column for column in REQUIRED_ID_COLUMNS if column not in frame.columns]
    if missing_id:
        raise ValueError(f"{DATASET_NAME} is missing required ID columns: {missing_id}")

    missing_targets = [column for column in TARGET_COLUMNS if column not in frame.columns]
    if missing_targets:
        raise ValueError(f"{DATASET_NAME} is missing target columns: {missing_targets}")

    ensure_no_betting_columns(frame.columns)
    for column in ("season", "week"):
        pd.to_numeric(frame[column], errors="raise")
    for column in TARGET_COLUMNS:
        _coerce_regression_target(frame[column], column)


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    columns: list[str] = []
    for column in frame.columns:
        column_text = str(column)
        lowered = column_text.lower()
        if lowered in NON_FEATURE_EXACT:
            continue
        if lowered == "id" or lowered.endswith("_id") or lowered.endswith("id"):
            continue
        if any(fragment in lowered for fragment in NON_FEATURE_FRAGMENTS) and not (
            _is_safe_baseline_feature(column_text)
        ):
            continue
        if is_betting_column(column_text):
            continue

        dtype = frame[column].dtype
        if pd.api.types.is_datetime64_any_dtype(dtype):
            continue
        if not pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            continue
        columns.append(column_text)
    return columns


def _is_safe_baseline_feature(column: str) -> bool:
    lowered = column.lower()
    return lowered.endswith(
        (
            "_last3_average",
            "_season_to_date_average",
            "_prior_season_final8_average",
        )
    )


def _normalize_model_name(model_name: str) -> str:
    normalized = model_name.strip().lower()
    if normalized not in {"ridge", "histgb"}:
        raise ValueError("model_name must be 'ridge' or 'histgb'")
    return normalized


def _build_model(model_name: str) -> Pipeline | HistGradientBoostingRegressor:
    if model_name == "ridge":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("regressor", Ridge()),
            ]
        )
    if model_name == "histgb":
        return HistGradientBoostingRegressor(random_state=0)
    raise ValueError("model_name must be 'ridge' or 'histgb'")


def _weekly_walk_forward_predictions(
    frame: pd.DataFrame,
    config: ReceivingStatsBacktestConfig,
) -> pd.DataFrame:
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
                    "no prior player games are available for training"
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
        raise ValueError("No validation weeks with player games were found for the requested range")

    combined = pd.concat(predictions, ignore_index=True)
    return _sort_predictions(combined)


def _validation_weeks(frame: pd.DataFrame) -> list[int]:
    weeks = pd.to_numeric(frame["week"], errors="raise").dropna().unique()
    return [int(week) for week in sorted(weeks)]


def _fit_and_predict_week(
    train: pd.DataFrame,
    validate: pd.DataFrame,
    config: ReceivingStatsBacktestConfig,
    validation_season: int,
    validation_week: int,
) -> pd.DataFrame:
    feature_columns = list(config.feature_columns)
    x_train = train.loc[:, feature_columns]
    x_validate = validate.loc[:, feature_columns]
    target_predictions: dict[str, np.ndarray[Any, Any]] = {}
    target_bands: dict[str, dict[str, np.ndarray[Any, Any]]] = {}
    actuals: dict[str, np.ndarray[Any, Any]] = {}

    for spec in TARGET_SPECS:
        y_train = _coerce_regression_target(train[spec.name], spec.name)
        y_validate = _coerce_regression_target(validate[spec.name], spec.name)
        model = _build_model(config.model_name)
        model.fit(x_train, y_train)

        train_predictions = _clip_nonnegative(np.asarray(model.predict(x_train), dtype=float))
        validation_predictions = _clip_nonnegative(
            np.asarray(model.predict(x_validate), dtype=float)
        )
        residual_quantiles = np.quantile(
            np.asarray(y_train, dtype=float) - train_predictions,
            [0.1, 0.5, 0.9],
        )

        target_predictions[spec.name] = validation_predictions
        target_bands[spec.name] = _prediction_bands(validation_predictions, residual_quantiles)
        actuals[spec.name] = np.asarray(y_validate, dtype=float)

    training_seasons = sorted(int(season) for season in train["season"].unique())
    return _prediction_frame(
        train=train,
        validate=validate,
        config=config,
        validation_season=validation_season,
        validation_week=validation_week,
        training_start_season=training_seasons[0],
        training_end_season=training_seasons[-1],
        target_predictions=target_predictions,
        target_bands=target_bands,
        actuals=actuals,
    )


def _prediction_frame(
    train: pd.DataFrame,
    validate: pd.DataFrame,
    config: ReceivingStatsBacktestConfig,
    validation_season: int,
    validation_week: int,
    training_start_season: int,
    training_end_season: int,
    target_predictions: dict[str, np.ndarray[Any, Any]],
    target_bands: dict[str, dict[str, np.ndarray[Any, Any]]],
    actuals: dict[str, np.ndarray[Any, Any]],
) -> pd.DataFrame:
    features = validate.loc[:, list(config.feature_columns)].reset_index(drop=True)
    feature_hashes = [
        dataframe_fingerprint(features.iloc[[index]]) for index in range(len(features))
    ]

    data: dict[str, Any] = {
        "game_id": validate["game_id"].astype(str).to_numpy(),
        "season": validate["season"].astype(int).to_numpy(),
        "week": validate["week"].astype(int).to_numpy(),
        "player_id": validate["player_id"].astype(str).to_numpy(),
        "player_display_name": validate["player_display_name"].astype(str).to_numpy(),
        "position": validate["position"].astype(str).to_numpy(),
        "team": validate["team"].astype(str).to_numpy(),
        "opponent_team": validate["opponent_team"].astype(str).to_numpy(),
        "validation_season": int(validation_season),
        "validation_week": int(validation_week),
        "model_name": config.model_name,
        "model_version": MODEL_VERSION,
        "training_start_season": int(training_start_season),
        "training_end_season": int(training_end_season),
        "training_row_count": int(len(train)),
        "feature_snapshot_hash": feature_hashes,
    }

    for spec in TARGET_SPECS:
        data[spec.predicted_column] = target_predictions[spec.name].astype(float)
    for spec in TARGET_SPECS:
        bands = target_bands[spec.name]
        data[f"{spec.name}_p10"] = bands["p10"].astype(float)
        data[f"{spec.name}_p50"] = bands["p50"].astype(float)
        data[f"{spec.name}_p90"] = bands["p90"].astype(float)
    for spec in TARGET_SPECS:
        data[spec.actual_column] = actuals[spec.name].astype(float)

    for spec in TARGET_SPECS:
        for baseline_name, feature_column in _baseline_feature_columns(
            config.feature_columns
        ).get(spec.name, {}).items():
            data[_baseline_prediction_column(spec.name, baseline_name)] = (
                validate[feature_column].astype(float).to_numpy()
            )

    return pd.DataFrame(data)


def _prediction_bands(
    predictions: np.ndarray[Any, Any],
    residual_quantiles: np.ndarray[Any, Any],
) -> dict[str, np.ndarray[Any, Any]]:
    raw = np.vstack(
        [
            predictions + float(residual_quantiles[0]),
            predictions + float(residual_quantiles[1]),
            predictions + float(residual_quantiles[2]),
        ]
    ).T
    sorted_bands = np.sort(_clip_nonnegative(raw), axis=1)
    return {
        "p10": sorted_bands[:, 0],
        "p50": sorted_bands[:, 1],
        "p90": sorted_bands[:, 2],
    }


def _clip_nonnegative(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    clipped: np.ndarray[Any, Any] = np.clip(values.astype(float), 0.0, None)
    return clipped


def _coerce_regression_target(series: pd.Series, column: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"Target column {column!r} contains missing values")
    if not pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(
        series.dtype
    ):
        raise ValueError(f"Target column {column!r} must be numeric")
    return series.astype(float)


def _metrics_report(
    predictions: pd.DataFrame,
    config: ReceivingStatsBacktestConfig,
) -> dict[str, Any]:
    target_metrics: dict[str, Any] = {}
    baseline_features = _baseline_feature_columns(config.feature_columns)
    for spec in TARGET_SPECS:
        actual = predictions[spec.actual_column]
        predicted = predictions[spec.predicted_column]
        metrics: dict[str, Any] = _regression_metrics(actual, predicted)
        metrics.update(
            {
                "interval_coverage_p10_p90": _interval_coverage(
                    actual,
                    predictions[f"{spec.name}_p10"],
                    predictions[f"{spec.name}_p90"],
                ),
                "baselines": _baseline_metrics(
                    predictions=predictions,
                    spec=spec,
                    baseline_features=baseline_features.get(spec.name, {}),
                ),
            }
        )
        target_metrics[spec.name] = metrics

    return {
        "run_id": config.run_id(),
        "report_name": config.report_name(),
        "mode": config.mode,
        "model_name": config.model_name,
        "model_version": MODEL_VERSION,
        "start_season": config.start_season,
        "end_season": config.end_season,
        "target_columns": list(TARGET_COLUMNS),
        "feature_columns": list(config.feature_columns),
        "feature_count": len(config.feature_columns),
        "data_hash": config.data_hash,
        "prediction_count": int(len(predictions)),
        "targets": target_metrics,
        "by_season": _grouped_metrics(predictions, ["validation_season"]),
        "by_season_week": _grouped_metrics(
            predictions,
            ["validation_season", "validation_week"],
        ),
    }


def _grouped_metrics(
    predictions: pd.DataFrame,
    group_columns: list[str],
) -> list[dict[str, Any]]:
    grouped: list[dict[str, Any]] = []
    for keys, group in predictions.groupby(group_columns, sort=True):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        metrics: dict[str, Any] = {
            str(column): int(value)
            for column, value in zip(group_columns, key_values, strict=True)
        }
        metrics["prediction_count"] = int(len(group))
        if "validation_week" in group_columns:
            metrics["training_start_season"] = int(group["training_start_season"].iloc[0])
            metrics["training_end_season"] = int(group["training_end_season"].iloc[0])
            metrics["training_row_count"] = int(group["training_row_count"].iloc[0])
        metrics["targets"] = {
            spec.name: _regression_metrics(group[spec.actual_column], group[spec.predicted_column])
            for spec in TARGET_SPECS
        }
        grouped.append(metrics)
    return grouped


def _regression_metrics(
    actual: pd.Series | np.ndarray[Any, Any],
    predicted: pd.Series | np.ndarray[Any, Any],
) -> dict[str, float | None]:
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    if len(y_true) == 0:
        return {
            "mae": None,
            "rmse": None,
            "r2": None,
            "mean_actual": None,
            "mean_predicted": None,
        }
    residuals = y_true - y_pred
    return {
        "mae": _finite_or_none(float(np.mean(np.abs(residuals)))),
        "rmse": _finite_or_none(float(np.sqrt(np.mean(np.square(residuals))))),
        "r2": _r2_score_or_none(y_true, y_pred),
        "mean_actual": _finite_or_none(float(np.mean(y_true))),
        "mean_predicted": _finite_or_none(float(np.mean(y_pred))),
    }


def _r2_score_or_none(
    actual: np.ndarray[Any, Any],
    predicted: np.ndarray[Any, Any],
) -> float | None:
    if len(actual) < 2:
        return None
    total_sum_squares = float(np.sum(np.square(actual - np.mean(actual))))
    if total_sum_squares == 0.0:
        return None
    residual_sum_squares = float(np.sum(np.square(actual - predicted)))
    return _finite_or_none(1.0 - (residual_sum_squares / total_sum_squares))


def _interval_coverage(
    actual: pd.Series | np.ndarray[Any, Any],
    lower: pd.Series | np.ndarray[Any, Any],
    upper: pd.Series | np.ndarray[Any, Any],
) -> float | None:
    y_true = np.asarray(actual, dtype=float)
    y_lower = np.asarray(lower, dtype=float)
    y_upper = np.asarray(upper, dtype=float)
    covered = (y_true >= y_lower) & (y_true <= y_upper)
    return _finite_or_none(float(np.mean(covered)))


def _baseline_metrics(
    predictions: pd.DataFrame,
    spec: TargetSpec,
    baseline_features: dict[str, str],
) -> dict[str, dict[str, Any]]:
    baselines: dict[str, dict[str, Any]] = {}
    for baseline_name, feature_column in baseline_features.items():
        prediction_column = _baseline_prediction_column(spec.name, baseline_name)
        if prediction_column not in predictions.columns:
            continue
        comparable = predictions[[spec.actual_column, prediction_column]].dropna()
        metrics: dict[str, Any] = _regression_metrics(
            comparable[spec.actual_column],
            comparable[prediction_column],
        )
        metrics["feature_column"] = feature_column
        metrics["prediction_count"] = int(len(comparable))
        baselines[baseline_name] = metrics
    return baselines


def _baseline_feature_columns(
    feature_columns: tuple[str, ...],
) -> dict[str, dict[str, str]]:
    columns: dict[str, dict[str, str]] = {}
    for spec in TARGET_SPECS:
        for baseline_name in BASELINE_NAMES:
            feature_column = _find_baseline_feature_column(
                target_name=spec.name,
                baseline_name=baseline_name,
                feature_columns=feature_columns,
            )
            if feature_column is None:
                continue
            columns.setdefault(spec.name, {})[baseline_name] = feature_column
    return columns


def _find_baseline_feature_column(
    target_name: str,
    baseline_name: str,
    feature_columns: tuple[str, ...],
) -> str | None:
    normalized_features = {_normalize_feature_name(column): column for column in feature_columns}
    for candidate in _baseline_exact_candidates(target_name, baseline_name):
        normalized = _normalize_feature_name(candidate)
        if normalized in normalized_features:
            return normalized_features[normalized]

    aliases = tuple(_normalize_feature_name(alias) for alias in TARGET_ALIASES[target_name])
    for column in feature_columns:
        normalized = _normalize_feature_name(column)
        if not any(alias in normalized for alias in aliases):
            continue
        if _matches_baseline_name(normalized, baseline_name):
            return column
    return None


def _baseline_exact_candidates(target_name: str, baseline_name: str) -> tuple[str, ...]:
    aliases = TARGET_ALIASES[target_name]
    suffixes: tuple[str, ...]
    if baseline_name == "last3_average":
        suffixes = ("last3_avg", "last_3_avg", "avg_last3", "rolling3_avg", "rolling_3_avg")
    elif baseline_name == "season_to_date_average":
        suffixes = (
            "season_to_date_avg",
            "season_to_date_average",
            "season_avg",
            "ytd_avg",
        )
    elif baseline_name == "prior_season_final8_average":
        suffixes = (
            "prior_season_final8_avg",
            "prior_season_final8_average",
            "prior_season_final_8_avg",
        )
    else:
        suffixes = ()

    candidates: list[str] = []
    for alias in aliases:
        for suffix in suffixes:
            candidates.extend(
                (
                    f"{alias}_{suffix}",
                    f"player_{alias}_{suffix}",
                    f"receiver_{alias}_{suffix}",
                )
            )
    return tuple(candidates)


def _matches_baseline_name(normalized: str, baseline_name: str) -> bool:
    average_terms = ("avg", "average", "mean", "pergame")
    has_average_term = any(term in normalized for term in average_terms)
    if baseline_name == "last3_average":
        return has_average_term and ("last3" in normalized or "rolling3" in normalized)
    if baseline_name == "season_to_date_average":
        return has_average_term and (
            "seasontodate" in normalized
            or "yeartodate" in normalized
            or "ytd" in normalized
        )
    if baseline_name == "prior_season_final8_average":
        return has_average_term and "priorseason" in normalized and "final8" in normalized
    return False


def _normalize_feature_name(column: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", column.lower())


def _baseline_prediction_column(target_name: str, baseline_name: str) -> str:
    return f"baseline_{target_name}_{baseline_name}"


def _finite_or_none(value: float) -> float | None:
    if math.isfinite(value):
        return value
    return None


def _sort_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    return predictions.sort_values(
        ["season", "week", "game_id", "player_id"],
        kind="mergesort",
    ).reset_index(drop=True)
