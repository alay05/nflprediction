from __future__ import annotations

import json

from nflprediction.data.manifest import file_sha256, write_lock_manifest


def test_file_sha256_changes_with_content(tmp_path) -> None:
    path = tmp_path / "raw.parquet"
    path.write_bytes(b"first")
    first_hash = file_sha256(path)
    path.write_bytes(b"second")
    second_hash = file_sha256(path)

    assert first_hash != second_hash
    assert len(second_hash) == 64


def test_write_lock_manifest_records_dataset_hash(tmp_path) -> None:
    manifest_path = tmp_path / "manifests" / "nflverse_core_lock.json"
    write_lock_manifest(
        manifest_path,
        datasets=[
            {
                "name": "schedules",
                "seasons": [2024],
                "rows": 1,
                "path": "data/raw/schedules.parquet",
                "sha256": "a" * 64,
            }
        ],
        seasons=[2024],
        source_package="nflreadpy",
        source_version="1.2.3",
        fetched_at="2026-01-01T00:00:00Z",
    )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["source"] == {"package": "nflreadpy", "version": "1.2.3"}
    assert payload["datasets"][0]["sha256"] == "a" * 64
