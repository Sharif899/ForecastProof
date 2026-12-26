"""Deterministic synthetic demo data, labelled synthetic everywhere.

The generator models a plausible credit style classification problem and a
house price style regression problem with known signal, known noise and a
known group column, so slice and fairness outputs can be checked against a
ground truth the reader can inspect. No real person is represented.
"""

from __future__ import annotations

import math
import random
from typing import Any

from .errors import DataError

REGIONS = ["North", "South", "East", "West"]
CHANNELS = ["web", "branch", "partner"]
SEGMENTS = ["retail", "sme", "premium"]


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def make_classification(rows: int = 1200, *, seed: int = 42, drift: float = 0.0) -> list[dict[str, Any]]:
    if rows < 20 or rows > 200_000:
        raise DataError("synthetic row count must lie between 20 and 200000")
    rng = random.Random(seed)
    data: list[dict[str, Any]] = []
    for index in range(rows):
        region = REGIONS[rng.randrange(len(REGIONS))]
        channel = CHANNELS[rng.randrange(len(CHANNELS))]
        segment = SEGMENTS[rng.randrange(len(SEGMENTS))]
        age = int(min(78, max(19, rng.gauss(41 + drift * 4, 11))))
        income = round(max(9000.0, rng.lognormvariate(10.55 + drift * 0.12, 0.55)), 2)
        tenure_months = int(min(240, max(0, rng.expovariate(1.0 / 52.0))))
        utilisation = round(min(0.99, max(0.01, rng.betavariate(2.2, 3.4) + drift * 0.03)), 4)
        late_payments = 0
        draw = rng.random()
        if draw > 0.94:
            late_payments = 3
        elif draw > 0.86:
            late_payments = 2
        elif draw > 0.68:
            late_payments = 1
        savings_ratio = round(min(0.85, max(0.0, rng.betavariate(2.0, 4.5))), 4)
        score = (
            -0.15
            + 0.042 * (age - 41)
            + 0.000013 * (income - 42000)
            + 0.010 * tenure_months
            - 3.4 * utilisation
            - 1.05 * late_payments
            + 2.4 * savings_ratio
            + (0.22 if segment == "premium" else -0.12 if segment == "retail" else 0.0)
            + (0.14 if channel == "branch" else -0.08 if channel == "partner" else 0.0)
            + rng.gauss(0, 0.38)
        )
        probability = _sigmoid(score)
        approved = 1 if rng.random() < probability else 0
        row: dict[str, Any] = {
            "customer_id": f"SYN{index + 1:06d}",
            "age": age,
            "income": income,
            "tenure_months": tenure_months,
            "utilisation": utilisation,
            "late_payments": late_payments,
            "savings_ratio": savings_ratio,
            "region": region,
            "channel": channel,
            "segment": segment,
            "approved": approved,
            "synthetic": 1,
        }
        if rng.random() < 0.015:
            row["income"] = None
        if rng.random() < 0.01:
            row["savings_ratio"] = None
        data.append(row)
    return data


def make_regression(rows: int = 900, *, seed: int = 7) -> list[dict[str, Any]]:
    if rows < 20 or rows > 200_000:
        raise DataError("synthetic row count must lie between 20 and 200000")
    rng = random.Random(seed)
    data: list[dict[str, Any]] = []
    for index in range(rows):
        region = REGIONS[rng.randrange(len(REGIONS))]
        area = round(min(420.0, max(28.0, rng.gauss(128, 46))), 1)
        rooms = int(min(9, max(1, round(area / 34 + rng.gauss(0, 0.8)))))
        age_years = int(min(70, max(0, rng.expovariate(1.0 / 18.0))))
        distance_km = round(min(60.0, max(0.4, rng.expovariate(1.0 / 9.0))), 2)
        quality = round(min(10.0, max(1.0, rng.gauss(6.4, 1.7))), 2)
        region_effect = {"North": 9000, "South": 24000, "East": 15000, "West": 4000}[region]
        price = (
            26000
            + 1180 * area
            + 5200 * rooms
            - 640 * age_years
            - 1350 * distance_km
            + 6800 * quality
            + region_effect
            + rng.gauss(0, 14500)
        )
        data.append(
            {
                "listing_id": f"SYN{index + 1:06d}",
                "area_sqm": area,
                "rooms": rooms,
                "age_years": age_years,
                "distance_km": distance_km,
                "quality_score": quality,
                "region": region,
                "price": round(max(18000.0, price), 2),
                "synthetic": 1,
            }
        )
    return data


def make_drifted(rows: int = 800, *, seed: int = 99) -> list[dict[str, Any]]:
    """Same schema as the classification set with shifted distributions."""
    return make_classification(rows, seed=seed, drift=1.0)


CLASSIFICATION_FEATURES = [
    "age", "income", "tenure_months", "utilisation", "late_payments",
    "savings_ratio", "region", "channel", "segment",
]
REGRESSION_FEATURES = ["area_sqm", "rooms", "age_years", "distance_km", "quality_score", "region"]
