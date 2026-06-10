from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

BETTING_TERMS = (
    "bet",
    "odds",
    "line",
    "spread",
    "moneyline",
    "market",
    "wager",
    "book",
    "vig",
    "price",
    "implied",
    "overround",
    "stake",
    "bankroll",
    "clv",
)

BETTING_EXACT_COLUMNS = frozenset(
    {
        "line",
        "spread",
        "total",
        "odds",
        "moneyline",
        "price",
        "implied",
    }
)

BETTING_PHRASES = (
    "moneyline",
    "over_under",
    "overround",
    "closing_line",
    "opening_line",
    "spread_line",
    "total_line",
    "odds",
)


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    return path


def ensure_no_betting_columns(columns: list[str] | pd.Index) -> None:
    offending = [str(column) for column in columns if is_betting_column(str(column))]
    if offending:
        raise ValueError(f"Betting/odds columns are out of scope for v1: {offending}")


def is_betting_column(column: str) -> bool:
    lowered = column.lower()
    normalized = lowered.replace("-", "_")
    tokens = normalized.split("_")
    if normalized in BETTING_EXACT_COLUMNS:
        return True
    if any(phrase in normalized for phrase in BETTING_PHRASES):
        return True
    if "line" in tokens and bool({"closing", "open", "opening", "vegas"}.intersection(tokens)):
        return True
    return bool({"bet", "wager", "book", "vig", "clv", "stake", "bankroll"}.intersection(tokens))


def dataframe_fingerprint(frame: pd.DataFrame) -> str:
    normalized = frame.copy()
    normalized = normalized.reindex(sorted(normalized.columns), axis=1)
    payload = normalized.to_json(orient="split", date_format="iso", index=False)
    return hashlib.sha256(payload.encode()).hexdigest()
