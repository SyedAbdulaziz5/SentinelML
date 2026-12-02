"""The versioned feature schema: names, order, types and bounds."""

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd

from sentinelml.data.schema import SchemaError

# Increase this whenever a feature is added, removed, reordered or calculated differently.
FEATURE_SCHEMA_VERSION = "1.0.0"

HISTORY_DAYS = 30
MISSING = "(missing)"


@dataclass(frozen=True)
class Feature:
    name: str
    kind: Literal["numeric", "category"]
    description: str
    nullable: bool = False
    minimum: float | None = None
    maximum: float | None = None


FEATURES: tuple[Feature, ...] = (
    Feature("amount_log", "numeric", "log(1 + amount)", minimum=0),
    Feature("hour_sin", "numeric", "time of day, sine part", minimum=-1, maximum=1),
    Feature("hour_cos", "numeric", "time of day, cosine part", minimum=-1, maximum=1),
    Feature("card_count_1h", "numeric", "card's transactions in the previous hour", minimum=0),
    Feature("card_count_24h", "numeric", "card's transactions in the previous 24 hours", minimum=0),
    Feature("card_count_30d", "numeric", "card's transactions in the previous 30 days", minimum=0),
    Feature(
        "hours_since_last",
        "numeric",
        "hours since the card's last transaction; missing if none in 30 days",
        nullable=True,
        minimum=0,
        maximum=HISTORY_DAYS * 24,
    ),
    Feature(
        "amount_vs_card_mean",
        "numeric",
        "log amount minus log of the card's 30-day mean; missing without history",
        nullable=True,
    ),
    Feature("new_device", "numeric", "1 if unlike the card's last 30 days", minimum=0, maximum=1),
    Feature("new_email", "numeric", "1 if unlike the card's last 30 days", minimum=0, maximum=1),
    Feature("new_region", "numeric", "1 if unlike the card's last 30 days", minimum=0, maximum=1),
    Feature("product_category", "category", "as received"),
    Feature("card_network", "category", "as received"),
    Feature("card_type", "category", "as received"),
    Feature("billing_region", "category", "as received"),
    Feature("email_domain", "category", "as received"),
    Feature("device_type", "category", "as received"),
)
NAMES = [feature.name for feature in FEATURES]
NUMERIC = [feature.name for feature in FEATURES if feature.kind == "numeric"]
CATEGORICAL = [feature.name for feature in FEATURES if feature.kind == "category"]


def schema_fingerprint() -> str:
    """Hash of the definitions, to catch a change made without a new version."""
    content = json.dumps([asdict(feature) for feature in FEATURES], sort_keys=True)
    return hashlib.sha256(f"{FEATURE_SCHEMA_VERSION}{content}".encode()).hexdigest()


def validate_features(features: pd.DataFrame) -> None:
    """Raise SchemaError unless columns, order, types and bounds are exactly right."""
    if list(features.columns) != NAMES:
        raise SchemaError([f"feature columns are {list(features.columns)}, expected {NAMES}"])
    problems = []
    for feature in FEATURES:
        values = features[feature.name]
        expected = "float64" if feature.kind == "numeric" else "object"
        if str(values.dtype) != expected:
            problems.append(f"'{feature.name}' has type {values.dtype}, expected {expected}")
            continue
        if not feature.nullable and (missing := int(values.isna().sum())):
            problems.append(f"'{feature.name}' has {missing} missing values")
        if feature.kind == "numeric":
            numbers = values.dropna().to_numpy(dtype="float64")
            low = -np.inf if feature.minimum is None else feature.minimum
            high = np.inf if feature.maximum is None else feature.maximum
            outside = int((~np.isfinite(numbers) | (numbers < low) | (numbers > high)).sum())
            if outside:
                problems.append(f"'{feature.name}' has {outside} values out of bounds")
    if problems:
        raise SchemaError(problems)
