"""Labeled synthetic transactions for local demonstrations, tests and drift scenarios.

The patterns are invented. Results on this data say nothing about real fraud.

Fraud deliberately overlaps with legitimate activity: some fraud copies the normal
behavior of the card, and some legitimate purchases look unusual.
"""

import tomllib
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from sentinelml.data.schema import LABEL, to_canonical

DAY_SECONDS = 86_400
CARD_TESTING_BURST = 5

# Category: (share of purchases, amount multiplier)
CATEGORIES = {
    "groceries": (0.34, 0.8),
    "digital_goods": (0.20, 0.3),
    "fashion": (0.18, 1.2),
    "electronics": (0.12, 3.0),
    "travel": (0.08, 4.0),
    "gift_cards": (0.08, 1.0),
}
NETWORKS = {"visa": 0.6, "mastercard": 0.3, "american express": 0.07, "discover": 0.03}
CARD_TYPES = {"debit": 0.7, "credit": 0.3}
DEVICES = {"mobile": 0.6, "desktop": 0.4}
EMAIL_DOMAINS = {
    "mail.example": 0.5,
    "inbox.example": 0.25,
    "post.example": 0.15,
    "private.example": 0.07,
    "temporary.example": 0.03,
}
REGIONS = {f"region-{number:02d}": 1 / 20 for number in range(1, 21)}
UNFAMILIAR_CATEGORIES = ("crypto_vouchers", "event_tickets")

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


class DriftScenario(StrEnum):
    NONE = "none"
    HIGH_VALUE_SURGE = "high_value_surge"
    SHIFTED_HOURS = "shifted_hours"
    DEVICE_CHANGE = "device_change"
    UNFAMILIAR_CATEGORIES = "unfamiliar_categories"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FraudPatterns(StrictModel):
    """Share of fraud that follows each pattern. Must add up to 1."""

    takeover: float = Field(default=0.45, ge=0, le=1)
    card_testing: float = Field(default=0.30, ge=0, le=1)
    stealth: float = Field(default=0.25, ge=0, le=1)

    @model_validator(mode="after")
    def check_total(self) -> Self:
        if abs(self.takeover + self.card_testing + self.stealth - 1) > 1e-9:
            raise ValueError("fraud pattern shares must add up to 1")
        return self


class SyntheticConfig(StrictModel):
    seed: int = Field(default=42, ge=0)
    rows: int = Field(default=100_000, ge=100)
    cards: int = Field(default=5_000, ge=10)
    days: int = Field(default=180, ge=2)
    start: AwareDatetime = datetime(2025, 1, 1, tzinfo=UTC)
    fraud_rate: float = Field(default=0.03, gt=0, lt=0.5)
    unusual_legitimate_rate: float = Field(default=0.06, ge=0, le=1)
    patterns: FraudPatterns = FraudPatterns()
    drift: DriftScenario = DriftScenario.NONE
    # Drift affects whole days from this point in the period onwards.
    drift_start: float = Field(default=0.85, ge=0, lt=1)


def load_config(path: Path) -> SyntheticConfig:
    return SyntheticConfig.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))


def generate(config: SyntheticConfig) -> pd.DataFrame:
    """Return a canonical labeled dataset. The same config gives the same data."""
    rng = np.random.default_rng(config.seed)
    rows, cards = config.rows, config.cards

    profile = {
        "amount": rng.lognormal(3.4, 0.6, cards),
        "hour": rng.normal(15, 3, cards),
        "product_category": _pick(rng, {k: v[0] for k, v in CATEGORIES.items()}, cards),
        "card_network": _pick(rng, NETWORKS, cards),
        "card_type": _pick(rng, CARD_TYPES, cards),
        "billing_region": _pick(rng, REGIONS, cards),
        "email_domain": _pick(rng, EMAIL_DOMAINS, cards),
        "device_type": _pick(rng, DEVICES, cards),
    }
    activity = rng.gamma(1.5, 1.0, cards)
    card = rng.choice(cards, rows, p=activity / activity.sum())

    fraud = np.zeros(rows, dtype=bool)
    fraud[: round(rows * config.fraud_rate)] = True
    pattern = np.where(
        fraud,
        rng.choice(
            ["takeover", "card_testing", "stealth"],
            rows,
            p=[config.patterns.takeover, config.patterns.card_testing, config.patterns.stealth],
        ),
        "legitimate",
    )

    # Card testing: short bursts on one card.
    testing = np.flatnonzero(pattern == "card_testing")
    burst = np.arange(len(testing)) // CARD_TESTING_BURST
    burst_start = burst * CARD_TESTING_BURST
    card[testing] = card[testing[burst_start]]

    # Start from each card's normal behavior, with some natural variation.
    data: dict[str, Any] = {
        "card_network": profile["card_network"][card],
        "card_type": profile["card_type"][card],
    }
    for name, values, change_rate in (
        ("product_category", {k: v[0] for k, v in CATEGORIES.items()}, 0.6),
        ("billing_region", REGIONS, 0.05),
        ("email_domain", EMAIL_DOMAINS, 0.05),
        ("device_type", DEVICES, 0.2),
    ):
        data[name] = _replace(rng, profile[name][card], rng.random(rows) < change_rate, values)
    day = rng.integers(0, config.days, rows)
    hour = (profile["hour"][card] + rng.normal(0, 4, rows)) % 24
    factor = rng.lognormal(0, 0.6, rows)

    # Some legitimate purchases look suspicious: travel, gifts, a new phone.
    unusual = ~fraud & (rng.random(rows) < config.unusual_legitimate_rate)
    factor[unusual] *= rng.uniform(1.5, 6, int(unusual.sum()))
    hour[unusual] = rng.uniform(0, 24, int(unusual.sum()))
    data["billing_region"] = _replace(rng, data["billing_region"], unusual, REGIONS)
    data["device_type"] = _replace(rng, data["device_type"], unusual, DEVICES)

    # Account takeover: often larger, at night, from new details, in resellable goods.
    takeover = pattern == "takeover"
    factor[takeover] *= rng.lognormal(0.9, 0.6, int(takeover.sum()))
    night = takeover & (rng.random(rows) < 0.5)
    hour[night] = rng.uniform(0, 6, int(night.sum()))
    for name, values, rate in (
        ("product_category", {"electronics": 0.6, "gift_cards": 0.4}, 0.5),
        ("billing_region", REGIONS, 0.4),
        ("email_domain", {"private.example": 0.5, "temporary.example": 0.5}, 0.35),
        ("device_type", DEVICES, 0.6),
    ):
        data[name] = _replace(rng, data[name], takeover & (rng.random(rows) < rate), values)

    category_factor = pd.Series({k: v[1] for k, v in CATEGORIES.items()})
    amount = profile["amount"][card] * factor * category_factor[data["product_category"]].to_numpy()
    amount[testing] = rng.uniform(0.5, 12, len(testing))

    seconds = day * DAY_SECONDS + (hour * 3600).astype(np.int64)
    gaps = rng.integers(20, 240, len(testing))
    position = np.arange(len(testing)) - burst_start
    seconds[testing] = seconds[testing[burst_start]] + position * gaps
    seconds = np.minimum(seconds, config.days * DAY_SECONDS - 1)

    _apply_drift(rng, config, data, seconds, amount)

    # Gaps in the data do not depend on the label.
    for name, rate in (("email_domain", 0.08), ("device_type", 0.10)):
        data[name] = np.where(rng.random(rows) < rate, None, data[name].astype(object))

    frame = pd.DataFrame(
        {
            **data,
            "event_time": pd.Timestamp(config.start) + pd.to_timedelta(seconds, unit="s"),
            "amount": np.maximum(amount, 0.01).round(2),
            "card_id": [f"card-{number:06d}" for number in card],
            LABEL: fraud,
        }
    )
    # Shuffle before sorting so that ties in time do not reveal the label.
    frame = frame.iloc[rng.permutation(rows)].sort_values("event_time", kind="stable")
    frame["transaction_id"] = [f"syn-{number:09d}" for number in range(rows)]
    return to_canonical(frame)


def _apply_drift(
    rng: np.random.Generator,
    config: SyntheticConfig,
    data: dict[str, Any],
    seconds: IntArray,
    amount: FloatArray,
) -> None:
    """Change the distribution of later transactions. Labels are not touched."""
    if config.drift is DriftScenario.NONE:
        return
    later = seconds // DAY_SECONDS >= int(config.days * config.drift_start)

    def some(share: float) -> BoolArray:
        selected: BoolArray = later & (rng.random(len(later)) < share)
        return selected

    match config.drift:
        case DriftScenario.HIGH_VALUE_SURGE:
            rows = some(0.4)
            amount[rows] *= rng.uniform(4, 10, int(rows.sum()))
        case DriftScenario.SHIFTED_HOURS:
            rows = some(0.5)
            night = rng.integers(0, 6 * 3600, int(rows.sum()))
            seconds[rows] = seconds[rows] // DAY_SECONDS * DAY_SECONDS + night
        case DriftScenario.DEVICE_CHANGE:
            data["device_type"] = _replace(rng, data["device_type"], some(0.7), {"tablet": 1.0})
        case DriftScenario.UNFAMILIAR_CATEGORIES:
            unfamiliar = dict.fromkeys(UNFAMILIAR_CATEGORIES, 1 / len(UNFAMILIAR_CATEGORIES))
            data["product_category"] = _replace(
                rng, data["product_category"], some(0.3), unfamiliar
            )


def _pick(rng: np.random.Generator, weights: dict[str, float], size: int) -> npt.NDArray[Any]:
    shares = np.array(list(weights.values()))
    return rng.choice(np.array(list(weights), dtype=object), size, p=shares / shares.sum())


def _replace(
    rng: np.random.Generator, values: npt.NDArray[Any], rows: BoolArray, weights: dict[str, float]
) -> npt.NDArray[Any]:
    """Return a copy with the selected rows drawn again from the given weights."""
    result = values.copy()
    result[rows] = _pick(rng, weights, int(rows.sum()))
    return result
