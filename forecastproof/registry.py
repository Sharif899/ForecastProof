"""Experiment and model registry with content fingerprints.

The registry is one JSON document written atomically. Every record carries a
fingerprint of its config, data fingerprint and metrics, so two runs with
the same fingerprint are the same experiment and a changed number cannot
hide behind a reused name.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .errors import DataError, RegistryError
from .stats import mean
from .utils import atomic_write_text, clean_number, fingerprint, read_text_capped

REGISTRY_VERSION = 1
HIGHER_IS_BETTER = {
    "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "roc_auc",
    "average_precision", "r2", "precision", "recall", "f1", "coverage",
}
LOWER_IS_BETTER = {
    "mae", "mse", "rmse", "log_loss", "brier", "ece", "mce", "mape", "smape",
    "error_rate", "median_absolute_error",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def metric_direction(metric: str) -> str:
    lowered = metric.lower()
    if lowered in HIGHER_IS_BETTER:
        return "higher"
    if lowered in LOWER_IS_BETTER:
        return "lower"
    return "unknown"


class Registry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.records: list[dict[str, Any]] = []
        if self.path.is_file():
            self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(read_text_capped(self.path))
        except (ValueError, DataError) as exc:
            raise RegistryError(f"registry file is corrupt: {self.path} ({exc})") from exc
        if not isinstance(payload, dict) or payload.get("version") != REGISTRY_VERSION:
            raise RegistryError("registry version is not supported")
        records = payload.get("records")
        if not isinstance(records, list):
            raise RegistryError("registry records must be a list")
        for record in records:
            if not isinstance(record, dict) or "id" not in record or "name" not in record:
                raise RegistryError("registry contains a malformed record")
        self.records = records

    def save(self) -> Path:
        payload = {"version": REGISTRY_VERSION, "records": self.records}
        return atomic_write_text(self.path, json.dumps(clean_number(payload), indent=2, sort_keys=True) + "\n")

    def register(
        self,
        name: str,
        *,
        model_kind: str,
        metrics: dict[str, Any],
        config: dict[str, Any] | None = None,
        data_fingerprint: str | None = None,
        features: Sequence[str] | None = None,
        target: str | None = None,
        notes: str = "",
        tags: Sequence[str] | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        if not name or not name.strip():
            raise RegistryError("experiment name cannot be empty")
        if not model_kind or not model_kind.strip():
            raise RegistryError("model kind cannot be empty")
        if not isinstance(metrics, dict) or not metrics:
            raise RegistryError("metrics must be a non empty object")
        numeric_metrics: dict[str, float] = {}
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            numeric_metrics[str(key)] = float(value)
        if not numeric_metrics:
            raise RegistryError("metrics must contain at least one numeric value")
        identity = {
            "name": name.strip(),
            "model_kind": model_kind.strip(),
            "config": config or {},
            "data_fingerprint": data_fingerprint,
            "features": list(features or []),
            "target": target,
            "metrics": numeric_metrics,
        }
        record_id = fingerprint(identity)[:16]
        existing = self.get(record_id)
        if existing is not None:
            return existing
        record = {
            "id": record_id,
            "name": name.strip(),
            "model_kind": model_kind.strip(),
            "metrics": numeric_metrics,
            "config": config or {},
            "data_fingerprint": data_fingerprint,
            "features": list(features or []),
            "target": target,
            "notes": notes,
            "tags": sorted({str(tag) for tag in (tags or [])}),
            "created_at": created_at or utc_now(),
            "fingerprint": fingerprint(identity),
        }
        self.records.append(record)
        self.save()
        return record

    def get(self, record_id: str) -> dict[str, Any] | None:
        for record in self.records:
            if record["id"] == record_id:
                return record
        return None

    def find(self, name: str) -> list[dict[str, Any]]:
        return [record for record in self.records if record["name"] == name]

    def list(self, *, tag: str | None = None, model_kind: str | None = None) -> list[dict[str, Any]]:
        records = list(self.records)
        if tag is not None:
            records = [record for record in records if tag in record.get("tags", [])]
        if model_kind is not None:
            records = [record for record in records if record["model_kind"] == model_kind]
        return sorted(records, key=lambda record: (record.get("created_at", ""), record["id"]))

    def best(self, metric: str, *, direction: str | None = None) -> dict[str, Any] | None:
        candidates = [record for record in self.records if metric in record["metrics"]]
        if not candidates:
            return None
        resolved = direction or metric_direction(metric)
        if resolved not in {"higher", "lower"}:
            raise RegistryError(f"direction for metric {metric!r} is unknown, pass higher or lower")
        if resolved == "higher":
            return max(candidates, key=lambda record: record["metrics"][metric])
        return min(candidates, key=lambda record: record["metrics"][metric])

    def leaderboard(self, metric: str, *, direction: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
        if limit <= 0:
            raise RegistryError("leaderboard limit must be positive")
        resolved = direction or metric_direction(metric)
        if resolved not in {"higher", "lower"}:
            raise RegistryError(f"direction for metric {metric!r} is unknown, pass higher or lower")
        candidates = [record for record in self.records if metric in record["metrics"]]
        candidates.sort(key=lambda record: record["metrics"][metric], reverse=(resolved == "higher"))
        return [
            {
                "rank": index + 1,
                "id": record["id"],
                "name": record["name"],
                "model_kind": record["model_kind"],
                metric: record["metrics"][metric],
                "created_at": record.get("created_at"),
            }
            for index, record in enumerate(candidates[:limit])
        ]

    def compare(self, left_id: str, right_id: str) -> dict[str, Any]:
        left = self.get(left_id)
        right = self.get(right_id)
        if left is None:
            raise RegistryError(f"experiment not found: {left_id}")
        if right is None:
            raise RegistryError(f"experiment not found: {right_id}")
        return compare_records(left, right)

    def delete(self, record_id: str) -> bool:
        before = len(self.records)
        self.records = [record for record in self.records if record["id"] != record_id]
        if len(self.records) == before:
            return False
        self.save()
        return True

    def summary(self) -> dict[str, Any]:
        metrics_seen: dict[str, list[float]] = {}
        for record in self.records:
            for key, value in record["metrics"].items():
                metrics_seen.setdefault(key, []).append(value)
        return {
            "path": str(self.path),
            "records": len(self.records),
            "model_kinds": sorted({record["model_kind"] for record in self.records}),
            "metrics": {
                key: {"count": len(values), "mean": mean(values), "min": min(values), "max": max(values)}
                for key, values in sorted(metrics_seen.items())
            },
        }


def compare_records(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    shared = sorted(set(left["metrics"]) & set(right["metrics"]))
    rows = []
    wins = {"left": 0, "right": 0, "tie": 0, "unknown": 0}
    for metric in shared:
        left_value = left["metrics"][metric]
        right_value = right["metrics"][metric]
        direction = metric_direction(metric)
        if left_value == right_value:
            winner = "tie"
        elif direction == "higher":
            winner = "left" if left_value > right_value else "right"
        elif direction == "lower":
            winner = "left" if left_value < right_value else "right"
        else:
            winner = "unknown"
        wins[winner] += 1
        rows.append(
            {
                "metric": metric,
                "direction": direction,
                "left": left_value,
                "right": right_value,
                "delta": right_value - left_value,
                "winner": winner,
            }
        )
    return {
        "left": {"id": left["id"], "name": left["name"], "model_kind": left["model_kind"]},
        "right": {"id": right["id"], "name": right["name"], "model_kind": right["model_kind"]},
        "same_data": left.get("data_fingerprint") == right.get("data_fingerprint")
        and left.get("data_fingerprint") is not None,
        "metrics": rows,
        "wins": wins,
        "only_left": sorted(set(left["metrics"]) - set(right["metrics"])),
        "only_right": sorted(set(right["metrics"]) - set(left["metrics"])),
    }
