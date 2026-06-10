from __future__ import annotations

import importlib
import importlib.metadata
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import pandas as pd

from nflprediction.data.manifest import file_sha256, relative_path, write_lock_manifest
from nflprediction.paths import ProjectPaths

Reader = Callable[..., Any]

DATASET_READERS: dict[str, tuple[str, ...]] = {
    "schedules": ("load_schedules", "import_schedules", "load_schedule"),
    "pbp": ("load_pbp", "import_pbp", "load_pbp_data"),
    "rosters": ("load_rosters", "import_rosters"),
    "player_week_stats": (
        "load_player_stats",
        "load_weekly_data",
        "import_weekly_data",
        "load_player_stats_weekly",
    ),
}


def fetch_nflverse_core(paths: ProjectPaths, seasons: Sequence[int]) -> Path:
    """Fetch core nflverse datasets to local raw Parquet files."""
    if not seasons:
        raise ValueError("at least one season is required")

    try:
        nflreadpy = importlib.import_module("nflreadpy")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "nflreadpy is required to fetch nflverse data. Install it with "
            '`python -m pip install -e ".[data]"`, then run '
            "`nflpred data fetch --seasons 2010:2025`."
        ) from exc

    paths.ensure()
    normalized_seasons = sorted({int(season) for season in seasons})
    source_version = _package_version(nflreadpy)
    datasets: list[dict[str, Any]] = []

    for dataset_name, reader_names in DATASET_READERS.items():
        reader = _find_reader(nflreadpy, dataset_name, reader_names)
        raw_frame = _read_dataset(reader, normalized_seasons)
        frame = _to_pandas(raw_frame)
        output_path = paths.raw / f"{dataset_name}.parquet"
        frame.to_parquet(output_path, index=False)
        datasets.append(
            {
                "name": dataset_name,
                "seasons": normalized_seasons,
                "rows": int(len(frame)),
                "path": relative_path(output_path, paths.root),
                "sha256": file_sha256(output_path),
            }
        )

    return write_lock_manifest(
        paths.manifests / "nflverse_core_lock.json",
        datasets=datasets,
        seasons=normalized_seasons,
        source_package="nflreadpy",
        source_version=source_version,
    )


def _package_version(module: Any) -> str | None:
    try:
        return importlib.metadata.version("nflreadpy")
    except importlib.metadata.PackageNotFoundError:
        version = getattr(module, "__version__", None)
        return str(version) if version is not None else None


def _find_reader(module: Any, dataset_name: str, candidates: Sequence[str]) -> Reader:
    for candidate in candidates:
        reader = getattr(module, candidate, None)
        if callable(reader):
            return cast(Reader, reader)
    joined = ", ".join(candidates)
    raise RuntimeError(
        f"Installed nflreadpy does not expose a reader for {dataset_name}. "
        f"Expected one of: {joined}."
    )


def _read_dataset(reader: Reader, seasons: Sequence[int]) -> Any:
    try:
        return reader(seasons=seasons)
    except TypeError:
        return reader(seasons)


def _to_pandas(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    to_pandas = getattr(value, "to_pandas", None)
    if callable(to_pandas):
        converted = to_pandas()
        if isinstance(converted, pd.DataFrame):
            return converted
    if isinstance(value, dict):
        frames = [_to_pandas(item) for item in value.values()]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return pd.DataFrame(value)
