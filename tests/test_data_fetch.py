from __future__ import annotations

import importlib
import importlib.metadata
import json
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from nflprediction.data import fetch as fetch_module
from nflprediction.data.fetch import fetch_nflverse_core
from nflprediction.data.manifest import file_sha256
from nflprediction.paths import ProjectPaths


def test_fetch_nflverse_core_requires_nflreadpy(monkeypatch, tmp_path) -> None:
    original_import_module = importlib.import_module

    def fake_import_module(name: str) -> Any:
        if name == "nflreadpy":
            raise ModuleNotFoundError(name)
        return original_import_module(name)

    monkeypatch.setattr(fetch_module.importlib, "import_module", fake_import_module)

    with pytest.raises(RuntimeError, match="nflreadpy is required"):
        fetch_nflverse_core(ProjectPaths(tmp_path), seasons=[2024])


def test_fetch_nflverse_core_writes_raw_files_and_manifest(monkeypatch, tmp_path) -> None:
    original_import_module = importlib.import_module
    fake_nflreadpy = SimpleNamespace(
        __version__="fake-version",
        load_schedules=lambda seasons: pd.DataFrame({"season": seasons, "game_id": ["g1"]}),
        load_pbp=lambda seasons: pd.DataFrame({"season": seasons, "game_id": ["g1"]}),
        load_rosters=lambda seasons: pd.DataFrame({"season": seasons, "player_id": ["p1"]}),
        load_player_stats=lambda seasons: pd.DataFrame({"season": seasons, "player_id": ["p1"]}),
    )

    def fake_import_module(name: str) -> Any:
        if name == "nflreadpy":
            return fake_nflreadpy
        return original_import_module(name)

    def fake_version(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(fetch_module.importlib, "import_module", fake_import_module)
    monkeypatch.setattr(fetch_module.importlib.metadata, "version", fake_version)

    paths = ProjectPaths(tmp_path)
    manifest_path = fetch_nflverse_core(paths, seasons=[2024, 2024])

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    datasets = {dataset["name"]: dataset for dataset in payload["datasets"]}

    assert payload["source"] == {"package": "nflreadpy", "version": "fake-version"}
    assert payload["seasons"] == [2024]
    assert set(datasets) == {"schedules", "pbp", "rosters", "player_week_stats"}
    assert datasets["schedules"]["rows"] == 1
    assert datasets["schedules"]["sha256"] == file_sha256(paths.raw / "schedules.parquet")
