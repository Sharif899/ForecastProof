"""Shared helpers: safe input output, hashing and value coercion.

Security posture lives here. Files are read with size caps, written
atomically, and never evaluated as code. Numbers are coerced strictly so a
value such as ``"1e999"`` or ``"nan"`` cannot silently poison a metric.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

from .errors import DataError, ReportError

MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_ROWS = 2_000_000
MAX_COLUMNS = 2_000
MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nil", "?"}


def is_missing(value: Any) -> bool:
    """Return True when a cell should be treated as absent."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in MISSING_TOKENS:
        return True
    return False


def to_float(value: Any, *, context: str = "value") -> float:
    """Coerce a cell to a finite float or raise DataError with context."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "")
        if text.endswith("%"):
            text = text[:-1].strip()
            try:
                number = float(text) / 100.0
            except ValueError as exc:
                raise DataError(f"{context} is not numeric: {value!r}") from exc
        else:
            try:
                number = float(text)
            except ValueError as exc:
                raise DataError(f"{context} is not numeric: {value!r}") from exc
    else:
        raise DataError(f"{context} is not numeric: {value!r}")
    if not math.isfinite(number):
        raise DataError(f"{context} is not finite: {value!r}")
    return number


def try_float(value: Any) -> float | None:
    """Return a finite float for numeric cells and None otherwise."""
    if is_missing(value):
        return None
    try:
        return to_float(value)
    except DataError:
        return None


def to_label(value: Any) -> str:
    """Normalise a class label to a stable string form."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def require_rows(rows: Sequence[dict[str, Any]], *, context: str = "dataset") -> None:
    if not rows:
        raise DataError(f"{context} has no rows")
    if len(rows) > MAX_ROWS:
        raise DataError(f"{context} exceeds the {MAX_ROWS} row safety cap")


def require_column(rows: Sequence[dict[str, Any]], column: str) -> None:
    if not column or not isinstance(column, str):
        raise DataError("column name must be a non empty string")
    if rows and all(column not in row for row in rows):
        raise DataError(f"column {column!r} is not present in any row")


def columns_of(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Return column names in first seen order across all rows."""
    seen: dict[str, None] = {}
    for row in rows:
        for key in row:
            if key not in seen:
                seen[key] = None
                if len(seen) > MAX_COLUMNS:
                    raise DataError(f"dataset exceeds the {MAX_COLUMNS} column safety cap")
    return list(seen)


def read_text_capped(path: str | Path, *, max_bytes: int = MAX_INPUT_BYTES) -> str:
    target = Path(path)
    if not target.is_file():
        raise DataError(f"input file does not exist: {target}")
    size = target.stat().st_size
    if size > max_bytes:
        raise DataError(f"input file is {size} bytes, above the {max_bytes} byte cap")
    try:
        return target.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataError(f"input file is not valid UTF 8 text: {target}") from exc


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Write text atomically so a crash never leaves a half written report."""
    target = Path(path)
    if target.suffix == "" and target.is_dir():
        raise ReportError(f"output path is a directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=str(target.parent), prefix=".forecastproof.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return target


def canonical_json(payload: Any) -> str:
    """Stable JSON text used for fingerprints and registry storage."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def fingerprint(payload: Any) -> str:
    """SHA 256 fingerprint of any JSON serialisable payload."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def short_fingerprint(payload: Any, length: int = 16) -> str:
    if length < 8 or length > 64:
        raise DataError("fingerprint length must be between 8 and 64")
    return fingerprint(payload)[:length]


def round_float(value: float, digits: int = 6) -> float:
    if not math.isfinite(value):
        raise DataError("cannot round a non finite value")
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0 else rounded


def clean_number(value: Any) -> Any:
    """Round floats for display while leaving other JSON values untouched."""
    if isinstance(value, float):
        return round_float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: clean_number(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_number(item) for item in value]
    return value


def clamp(value: float, low: float, high: float) -> float:
    if low > high:
        raise DataError("clamp lower bound exceeds upper bound")
    return max(low, min(high, value))


def chunked(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    if size <= 0:
        raise DataError("chunk size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def safe_ratio(numerator: float, denominator: float, *, default: float = 0.0) -> float:
    if denominator == 0:
        return default
    return numerator / denominator
