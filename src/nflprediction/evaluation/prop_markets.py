from __future__ import annotations

import importlib
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nflprediction.paths import ProjectPaths
from nflprediction.utils import sha256_file, stable_json_hash, write_json

RECEIVING_PROP_STATS = frozenset({"receiving_yards", "receptions", "targets"})
NORMAL_80_Z = 1.2815515655446004
MIN_SIGMA = 1e-6

MARKET_REQUIRED_COLUMNS = (
    "source",
    "book",
    "snapshot_timestamp",
    "commence_time",
    "season",
    "week",
    "game_id",
    "player_id",
    "player_name",
    "team",
    "opponent_team",
    "stat_type",
    "line",
    "over_price",
    "under_price",
    "over_no_vig_probability",
    "under_no_vig_probability",
)

PREDICTION_ID_COLUMNS = (
    "game_id",
    "season",
    "week",
    "player_id",
    "player_display_name",
    "team",
    "opponent_team",
)

NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})


@dataclass(frozen=True)
class ReceivingPropSpec:
    stat_type: str
    predicted_column: str
    p10_column: str
    p90_column: str
    actual_column: str


PROP_SPECS = {
    "receiving_yards": ReceivingPropSpec(
        stat_type="receiving_yards",
        predicted_column="predicted_receiving_yards",
        p10_column="receiving_yards_p10",
        p90_column="receiving_yards_p90",
        actual_column="actual_receiving_yards",
    ),
    "receptions": ReceivingPropSpec(
        stat_type="receptions",
        predicted_column="predicted_receptions",
        p10_column="receptions_p10",
        p90_column="receptions_p90",
        actual_column="actual_receptions",
    ),
    "targets": ReceivingPropSpec(
        stat_type="targets",
        predicted_column="predicted_targets",
        p10_column="targets_p10",
        p90_column="targets_p90",
        actual_column="actual_targets",
    ),
}


def evaluate_receiving_prop_markets(
    paths: ProjectPaths,
    predictions_report: Path,
    markets_path: Path | None = None,
    edge_threshold: float = 0.02,
    selected_book: str | None = None,
    output_name: str | None = None,
) -> Path:
    """Evaluate receiving stat model predictions against normalized prop markets."""

    if edge_threshold < 0:
        raise ValueError("edge_threshold must be non-negative")

    predictions_path = _predictions_path(predictions_report)
    market_file = markets_path or paths.processed / "prop_markets.parquet"
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {predictions_path}")
    if not market_file.exists():
        raise FileNotFoundError(f"Missing normalized prop markets: {market_file}")

    predictions = pd.read_parquet(predictions_path)
    markets = pd.read_parquet(market_file)
    prediction_rows = _receiving_prediction_rows(predictions)
    market_rows = _receiving_market_rows(markets, selected_book)

    payout_helper, payout_helper_source = _payout_helper()
    picks = _score_candidates(
        _join_prediction_markets(prediction_rows, market_rows),
        edge_threshold=edge_threshold,
        payout_helper=payout_helper,
    )
    picks = _sort_picks(picks)

    report_name = output_name or _default_report_name(
        predictions_report=predictions_report,
        markets_path=market_file,
        edge_threshold=edge_threshold,
        selected_book=selected_book,
    )
    report_dir = paths.reports / "prop_markets" / report_name
    report_dir.mkdir(parents=True, exist_ok=True)
    picks.to_parquet(report_dir / "picks.parquet", index=False)
    write_json(
        report_dir / "metrics.json",
        _metrics_report(
            picks=picks,
            report_name=report_name,
            predictions_report=predictions_report,
            predictions_path=predictions_path,
            markets_path=market_file,
            edge_threshold=edge_threshold,
            selected_book=selected_book,
            payout_helper_source=payout_helper_source,
        ),
    )
    return report_dir


def _predictions_path(predictions_report: Path) -> Path:
    if predictions_report.name == "predictions.parquet":
        return predictions_report
    return predictions_report / "predictions.parquet"


def _receiving_prediction_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    required = [*PREDICTION_ID_COLUMNS]
    for spec in PROP_SPECS.values():
        required.extend(
            [
                spec.predicted_column,
                spec.p10_column,
                spec.p90_column,
                spec.actual_column,
            ]
        )
    _require_columns(predictions, required, "predictions.parquet")

    rows: list[pd.DataFrame] = []
    base = predictions.loc[:, list(PREDICTION_ID_COLUMNS)].copy()
    base["prediction_row_id"] = np.arange(len(base), dtype=int)
    base = base.rename(
        columns={
            "game_id": "prediction_game_id",
            "season": "prediction_season",
            "week": "prediction_week",
            "player_id": "prediction_player_id",
            "player_display_name": "prediction_player_name",
            "team": "prediction_team",
            "opponent_team": "prediction_opponent_team",
        }
    )
    base["prediction_game_id"] = _string_key(base["prediction_game_id"])
    base["prediction_player_id"] = _string_key(base["prediction_player_id"])
    base["prediction_normalized_player_name"] = _normalized_name_series(
        base["prediction_player_name"]
    )
    base["prediction_season"] = pd.to_numeric(
        base["prediction_season"],
        errors="raise",
    ).astype("Int64")
    base["prediction_week"] = pd.to_numeric(base["prediction_week"], errors="raise").astype(
        "Int64"
    )

    for spec in PROP_SPECS.values():
        stat = base.copy()
        stat["stat_type"] = spec.stat_type
        stat["predicted_mean"] = _numeric_column(
            predictions[spec.predicted_column],
            spec.predicted_column,
            allow_missing=False,
        )
        stat["prediction_p10"] = _numeric_column(
            predictions[spec.p10_column],
            spec.p10_column,
            allow_missing=False,
        )
        stat["prediction_p90"] = _numeric_column(
            predictions[spec.p90_column],
            spec.p90_column,
            allow_missing=False,
        )
        stat["actual_stat_value"] = _numeric_column(
            predictions[spec.actual_column],
            spec.actual_column,
            allow_missing=False,
        )
        rows.append(stat)

    return pd.concat(rows, ignore_index=True)


def _receiving_market_rows(markets: pd.DataFrame, selected_book: str | None) -> pd.DataFrame:
    _require_columns(markets, MARKET_REQUIRED_COLUMNS, "prop_markets.parquet")
    rows = markets.copy()
    rows["stat_type"] = rows["stat_type"].astype(str).str.strip().str.lower()
    rows = rows.loc[rows["stat_type"].isin(RECEIVING_PROP_STATS)].copy()
    if selected_book is not None:
        rows = rows.loc[
            rows["book"].astype(str).str.casefold().eq(selected_book.casefold())
        ].copy()

    rows["market_row_id"] = np.arange(len(rows), dtype=int)
    rows["market_game_id"] = _string_key(rows["game_id"])
    rows["market_player_id"] = _string_key(rows["player_id"])
    rows["market_normalized_player_name"] = _normalized_name_series(rows["player_name"])
    rows["market_season"] = pd.to_numeric(rows["season"], errors="raise").astype("Int64")
    rows["market_week"] = pd.to_numeric(rows["week"], errors="raise").astype("Int64")

    for column in (
        "line",
        "over_price",
        "under_price",
        "over_no_vig_probability",
        "under_no_vig_probability",
    ):
        rows[column] = _numeric_column(rows[column], column, allow_missing=False)

    _validate_probability(rows["over_no_vig_probability"], "over_no_vig_probability")
    _validate_probability(rows["under_no_vig_probability"], "under_no_vig_probability")
    return rows


def _join_prediction_markets(
    predictions: pd.DataFrame,
    markets: pd.DataFrame,
) -> pd.DataFrame:
    if predictions.empty or markets.empty:
        return _empty_joined_frame(predictions, markets)

    matched_market_ids: set[int] = set()
    joined: list[pd.DataFrame] = []
    stages = (
        (
            "game_id_player_id",
            1,
            ("market_game_id", "market_player_id", "stat_type"),
            ("prediction_game_id", "prediction_player_id", "stat_type"),
            ("market_game_id", "market_player_id"),
            ("prediction_game_id", "prediction_player_id"),
        ),
        (
            "game_id_player_name",
            2,
            ("market_game_id", "market_normalized_player_name", "stat_type"),
            ("prediction_game_id", "prediction_normalized_player_name", "stat_type"),
            ("market_game_id", "market_normalized_player_name"),
            ("prediction_game_id", "prediction_normalized_player_name"),
        ),
        (
            "season_week_player_name",
            3,
            ("market_season", "market_week", "market_normalized_player_name", "stat_type"),
            (
                "prediction_season",
                "prediction_week",
                "prediction_normalized_player_name",
                "stat_type",
            ),
            ("market_season", "market_week", "market_normalized_player_name"),
            ("prediction_season", "prediction_week", "prediction_normalized_player_name"),
        ),
    )

    for (
        match_level,
        match_priority,
        market_keys,
        prediction_keys,
        market_available,
        pred_available,
    ) in stages:
        unmatched_markets = markets.loc[~markets["market_row_id"].isin(matched_market_ids)]
        stage_markets = _with_available_keys(unmatched_markets, market_available)
        stage_predictions = _with_available_keys(predictions, pred_available)
        if stage_markets.empty or stage_predictions.empty:
            continue

        stage = stage_markets.merge(
            stage_predictions,
            how="inner",
            left_on=list(market_keys),
            right_on=list(prediction_keys),
            suffixes=("_market", "_prediction"),
        )
        if stage.empty:
            continue
        stage["match_level"] = match_level
        stage["match_priority"] = match_priority
        joined.append(stage)
        matched_market_ids.update(int(value) for value in stage["market_row_id"].unique())

    if not joined:
        return _empty_joined_frame(predictions, markets)
    return pd.concat(joined, ignore_index=True)


def _score_candidates(
    picks: pd.DataFrame,
    edge_threshold: float,
    payout_helper: Callable[[float], float],
) -> pd.DataFrame:
    rows = picks.copy()
    if rows.empty:
        return _add_empty_scoring_columns(rows)

    sigma = ((rows["prediction_p90"] - rows["prediction_p10"]) / (2 * NORMAL_80_Z)).clip(
        lower=MIN_SIGMA
    )
    z_scores = (rows["line"] - rows["predicted_mean"]) / sigma
    rows["model_over_probability"] = 1.0 - _normal_cdf_values(z_scores)
    rows["model_under_probability"] = 1.0 - rows["model_over_probability"]
    rows["over_edge"] = rows["model_over_probability"] - rows["over_no_vig_probability"]
    rows["under_edge"] = rows["model_under_probability"] - rows["under_no_vig_probability"]

    over_is_candidate = rows["over_edge"] >= rows["under_edge"]
    rows["candidate_side"] = np.where(over_is_candidate, "over", "under")
    rows["candidate_edge"] = np.where(
        over_is_candidate,
        rows["over_edge"],
        rows["under_edge"],
    )
    rows["selected_bet"] = rows["candidate_edge"] >= edge_threshold
    rows["side_price"] = np.where(
        rows["candidate_side"].eq("over"),
        rows["over_price"],
        rows["under_price"],
    )
    rows["payout_profit_per_unit_staked"] = [
        payout_helper(float(price)) for price in rows["side_price"]
    ]

    over_wins = rows["candidate_side"].eq("over") & rows["actual_stat_value"].gt(rows["line"])
    under_wins = rows["candidate_side"].eq("under") & rows["actual_stat_value"].lt(rows["line"])
    pushes = rows["actual_stat_value"].eq(rows["line"])
    wins = over_wins | under_wins
    rows["bet_result"] = np.select(
        [pushes, wins],
        ["push", "win"],
        default="loss",
    )
    rows["candidate_profit"] = np.select(
        [pushes, wins],
        [0.0, rows["payout_profit_per_unit_staked"]],
        default=-1.0,
    )
    rows["profit"] = np.where(rows["selected_bet"], rows["candidate_profit"], 0.0)
    return rows


def _metrics_report(
    picks: pd.DataFrame,
    report_name: str,
    predictions_report: Path,
    predictions_path: Path,
    markets_path: Path,
    edge_threshold: float,
    selected_book: str | None,
    payout_helper_source: str,
) -> dict[str, Any]:
    metrics = _selection_metrics(picks)
    metrics.update(
        {
            "report_name": report_name,
            "predictions_report": str(predictions_report),
            "predictions_hash": sha256_file(predictions_path),
            "markets_path": str(markets_path),
            "markets_hash": sha256_file(markets_path),
            "edge_threshold": float(edge_threshold),
            "selected_book": selected_book,
            "payout_helper": payout_helper_source,
            "by_stat_type": _grouped_selection_metrics(picks, "stat_type"),
            "by_book": _grouped_selection_metrics(picks, "book"),
            "by_season": _grouped_selection_metrics(picks, "season"),
        }
    )
    return metrics


def _selection_metrics(picks: pd.DataFrame) -> dict[str, Any]:
    candidate_count = int(len(picks))
    if picks.empty or "selected_bet" not in picks:
        selected = picks.iloc[0:0]
    else:
        selected = picks.loc[picks["selected_bet"]]

    selected_bet_count = int(len(selected))
    wins = int(selected["bet_result"].eq("win").sum()) if selected_bet_count else 0
    losses = int(selected["bet_result"].eq("loss").sum()) if selected_bet_count else 0
    pushes = int(selected["bet_result"].eq("push").sum()) if selected_bet_count else 0
    decisions = wins + losses
    total_profit = float(selected["profit"].sum()) if selected_bet_count else 0.0
    return {
        "candidate_count": candidate_count,
        "selected_bet_count": selected_bet_count,
        "roi": _finite_or_none(total_profit / selected_bet_count)
        if selected_bet_count
        else None,
        "total_profit": _finite_or_none(total_profit) or 0.0,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "hit_rate": _finite_or_none(wins / decisions) if decisions else None,
        "average_edge": _finite_or_none(float(selected["candidate_edge"].mean()))
        if selected_bet_count
        else None,
    }


def _grouped_selection_metrics(picks: pd.DataFrame, group_column: str) -> list[dict[str, Any]]:
    if picks.empty or group_column not in picks:
        return []

    grouped: list[dict[str, Any]] = []
    for key, group in picks.groupby(group_column, sort=True, dropna=False):
        metrics = _selection_metrics(group)
        metrics[group_column] = _json_scalar(key)
        grouped.append(metrics)
    return grouped


def _default_report_name(
    predictions_report: Path,
    markets_path: Path,
    edge_threshold: float,
    selected_book: str | None,
) -> str:
    prediction_report_name = (
        predictions_report.parent.name
        if predictions_report.name == "predictions.parquet"
        else predictions_report.name
    )
    payload = {
        "prediction_report_name": prediction_report_name,
        "markets_hash": sha256_file(markets_path),
        "edge_threshold": float(edge_threshold),
        "selected_book": selected_book,
    }
    return f"receiving_props_{prediction_report_name}_{stable_json_hash(payload)[:16]}"


def _payout_helper() -> tuple[Callable[[float], float], str]:
    try:
        module = importlib.import_module("nflprediction.market.props")
    except ImportError:
        return _fallback_payout_profit_per_unit_staked, "local_fallback"

    helper = getattr(module, "payout_profit_per_unit_staked", None)
    if not callable(helper):
        return _fallback_payout_profit_per_unit_staked, "local_fallback"
    return helper, "nflprediction.market.props.payout_profit_per_unit_staked"


def _fallback_payout_profit_per_unit_staked(american_price: float) -> float:
    if not math.isfinite(american_price):
        raise ValueError(f"American odds must be finite, got {american_price!r}")
    if american_price > 0:
        return american_price / 100.0
    if american_price < 0:
        return 100.0 / abs(american_price)
    raise ValueError("American odds cannot be 0")


def _normal_cdf_values(values: pd.Series) -> np.ndarray[Any, Any]:
    return np.asarray([_normal_cdf(float(value)) for value in values], dtype=float)


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _normalized_name_series(series: pd.Series) -> pd.Series:
    return series.map(_normalize_player_name).astype(str)


def _normalize_player_name(value: object) -> str:
    if pd.isna(value):
        return ""
    tokens = re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).split()
    if tokens and tokens[-1] in NAME_SUFFIXES:
        tokens = tokens[:-1]
    return "".join(tokens)


def _string_key(series: pd.Series) -> pd.Series:
    return series.map(_string_key_value).astype(str)


def _string_key_value(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def _numeric_column(series: pd.Series, column: str, allow_missing: bool) -> pd.Series:
    numeric = pd.to_numeric(series, errors="raise").astype(float)
    if not allow_missing and numeric.isna().any():
        raise ValueError(f"Column {column!r} contains missing values")
    return numeric


def _validate_probability(series: pd.Series, column: str) -> None:
    invalid = series.lt(0.0) | series.gt(1.0)
    if invalid.any():
        raise ValueError(f"Column {column!r} must contain probabilities between 0 and 1")


def _with_available_keys(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    available = pd.Series(True, index=frame.index)
    for column in columns:
        values = frame[column]
        if pd.api.types.is_integer_dtype(values.dtype):
            available &= values.notna()
        else:
            available &= values.notna() & values.astype(str).ne("")
    return frame.loc[available]


def _require_columns(
    frame: pd.DataFrame,
    columns: list[str] | tuple[str, ...],
    source: str,
) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def _empty_joined_frame(predictions: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    base = markets.copy() if markets.empty else markets.iloc[0:0].copy()
    for column in predictions.columns:
        if column not in base.columns:
            base[column] = pd.Series(dtype=predictions[column].dtype)
    base["match_level"] = pd.Series(dtype="object")
    base["match_priority"] = pd.Series(dtype="int64")
    return base


def _add_empty_scoring_columns(rows: pd.DataFrame) -> pd.DataFrame:
    scored = rows.copy()
    for column in (
        "model_over_probability",
        "model_under_probability",
        "over_edge",
        "under_edge",
        "candidate_edge",
        "side_price",
        "payout_profit_per_unit_staked",
        "candidate_profit",
        "profit",
    ):
        scored[column] = pd.Series(dtype="float64")
    for column in ("candidate_side", "bet_result"):
        scored[column] = pd.Series(dtype="object")
    scored["selected_bet"] = pd.Series(dtype="bool")
    return scored


def _sort_picks(picks: pd.DataFrame) -> pd.DataFrame:
    sort_columns = [
        column
        for column in (
            "season",
            "week",
            "game_id",
            "stat_type",
            "book",
            "market_row_id",
            "prediction_row_id",
        )
        if column in picks.columns
    ]
    if not sort_columns:
        return picks.reset_index(drop=True)
    return picks.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)


def _finite_or_none(value: float) -> float | None:
    if math.isfinite(value):
        return value
    return None


def _json_scalar(value: object) -> object:
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value
