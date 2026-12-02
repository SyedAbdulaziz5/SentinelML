"""Turn canonical transactions into features.

Training and inference both call `build_features`. A training call passes thousands of
rows; a live call passes one row plus that card's recent transactions as history.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from sentinelml.data.schema import LABEL, validate
from sentinelml.features.definitions import (
    CATEGORICAL,
    HISTORY_DAYS,
    MISSING,
    NAMES,
    validate_features,
)

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
HISTORY_MS = HISTORY_DAYS * DAY_MS

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Window:
    """What happened in the same group before each row."""

    count: IntArray
    total: IntArray
    last_ms: IntArray  # Only meaningful where count > 0.


def build_features(frame: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return one row of features for each row of `frame`, in the same order.

    History features use only transactions strictly earlier than the row, from `frame`
    or `history`, within the previous 30 days. Labels are never used.
    """
    current = _checked(frame)
    combined = current
    if history is not None and not history.empty:
        earliest = current["event_time"].min() - pd.Timedelta(days=HISTORY_DAYS)
        past = _checked(history)
        combined = pd.concat([past[past["event_time"] >= earliest], current], ignore_index=True)
    rows = slice(len(combined) - len(current), None)

    times = _integers(combined["event_time"].astype("datetime64[ms, UTC]").astype("int64"))
    # Whole thousandths add up exactly, so a total does not depend on which other
    # rows are present. Floating point sums would differ between training and inference.
    thousandths = _integers((combined["amount"] * 1000).round())
    card = _groups(combined, ["card_id"])
    month = _earlier(card, times, thousandths, HISTORY_MS)
    known = month.count > 0

    amount_log = np.log1p(combined["amount"].to_numpy())
    mean = month.total / np.maximum(month.count, 1) / 1000
    angle = (times % DAY_MS) / DAY_MS * 2 * np.pi

    columns: dict[str, Any] = {
        "amount_log": amount_log,
        "hour_sin": np.sin(angle),
        "hour_cos": np.cos(angle),
        "card_count_1h": _earlier(card, times, thousandths, HOUR_MS).count,
        "card_count_24h": _earlier(card, times, thousandths, DAY_MS).count,
        "card_count_30d": month.count,
        "hours_since_last": np.where(known, (times - month.last_ms) / HOUR_MS, np.nan),
        "amount_vs_card_mean": np.where(known, amount_log - np.log1p(mean), np.nan),
    }
    for name, source in (
        ("new_device", "device_type"),
        ("new_email", "email_domain"),
        ("new_region", "billing_region"),
    ):
        seen = _earlier(_groups(combined, ["card_id", source]), times, thousandths, HISTORY_MS)
        present = combined[source].notna().to_numpy()
        columns[name] = known & present & (seen.count == 0)

    features = pd.DataFrame({name: np.asarray(v, dtype="float64") for name, v in columns.items()})
    for name in CATEGORICAL:
        features[name] = combined[name].astype(object).where(combined[name].notna(), MISSING)
        features[name] = features[name].astype(object)
    result = features.iloc[rows][NAMES].set_index(frame.index)
    validate_features(result)
    return result


def _checked(frame: pd.DataFrame) -> pd.DataFrame:
    # A fresh index, because columns are combined by position further down.
    unlabeled = frame.drop(columns=LABEL, errors="ignore").reset_index(drop=True)
    validate(unlabeled, require_label=False)
    return unlabeled


def _groups(frame: pd.DataFrame, names: list[str]) -> IntArray:
    return _integers(frame.groupby(names, sort=False, dropna=False).ngroup())


def _integers(values: pd.Series) -> IntArray:
    return np.asarray(values, dtype=np.int64)


def _earlier(group: IntArray, times: IntArray, values: IntArray, window: int) -> Window:
    """Summarize rows of the same group with time in [time - window, time).

    Each row gets one sortable number built from its group and time. Groups are spaced
    further apart than any window reaches, so a search never crosses into another group.
    """
    offset = times - times.min()
    key = group * (int(offset.max()) + window + 1) + offset
    order = np.argsort(key, kind="stable")
    ordered = key[order]
    first = np.searchsorted(ordered, key - window, side="left")
    end = np.searchsorted(ordered, key, side="left")
    totals = np.concatenate([[0], np.cumsum(values[order])])
    return Window(
        count=end - first,
        total=totals[end] - totals[first],
        last_ms=times[order][np.maximum(end - 1, 0)],
    )
