import numpy as np
import pandas as pd
import pytest

from sentinelml.data.schema import LABEL, SchemaError
from sentinelml.features.build import build_features
from sentinelml.features.definitions import (
    FEATURE_SCHEMA_VERSION,
    NAMES,
    schema_fingerprint,
    validate_features,
)


def test_future_transactions_do_not_change_earlier_features(frame: pd.DataFrame) -> None:
    before = build_features(frame).head(2_500)

    later = frame.index[2_500:]
    frame.loc[later, "amount"] = 999.0
    frame.loc[later, "device_type"] = "tablet"
    frame.loc[later, "card_id"] = frame["card_id"].iloc[0]

    pd.testing.assert_frame_equal(build_features(frame).head(2_500), before, check_exact=True)


def test_labels_do_not_change_features(frame: pd.DataFrame) -> None:
    flipped = frame.assign(**{LABEL: 1 - frame[LABEL]})
    pd.testing.assert_frame_equal(build_features(flipped), build_features(frame))


def test_single_transaction_matches_batch_exactly(frame: pd.DataFrame) -> None:
    """Live scoring sees one row and its card's past. It must equal the training value."""
    batch = build_features(frame)
    fraud = frame.index[frame[LABEL] == 1]
    for row in [0, 1, 4_999, *fraud[:40], *range(2_000, 2_040)]:
        current = frame.loc[[row]]
        same_card = frame["card_id"] == current["card_id"].iloc[0]
        past = frame[same_card & (frame["event_time"] < current["event_time"].iloc[0])]
        single = build_features(current, past)
        pd.testing.assert_frame_equal(single, batch.loc[[row]], check_exact=True)


def test_history_features_match_a_simple_calculation(frame: pd.DataFrame) -> None:
    features = build_features(frame)
    for row in range(3_000, 3_060):
        now = frame.loc[row]
        past = frame[
            (frame["card_id"] == now["card_id"])
            & (frame["event_time"] < now["event_time"])
            & (frame["event_time"] >= now["event_time"] - pd.Timedelta(days=30))
        ]
        actual = features.loc[row]
        recent = past["event_time"] >= now["event_time"] - pd.Timedelta(hours=24)
        assert actual["card_count_30d"] == len(past)
        assert actual["card_count_24h"] == recent.sum()
        if past.empty:
            assert np.isnan(actual["hours_since_last"])
            assert np.isnan(actual["amount_vs_card_mean"])
            assert actual["new_device"] == 0
            continue
        gap = (now["event_time"] - past["event_time"].max()) / pd.Timedelta(hours=1)
        assert actual["hours_since_last"] == pytest.approx(gap)
        expected = np.log1p(now["amount"]) - np.log1p(past["amount"].mean())
        assert actual["amount_vs_card_mean"] == pytest.approx(expected)
        is_new = pd.notna(now["device_type"]) and now["device_type"] not in set(
            past["device_type"].dropna()
        )
        assert actual["new_device"] == is_new


def test_same_moment_is_not_history(frame: pd.DataFrame) -> None:
    pair = frame.head(2).copy()
    pair["card_id"] = pd.array(["card-x"] * 2, dtype="string")
    pair["event_time"] = pair["event_time"].iloc[0]
    assert build_features(pair)["card_count_30d"].tolist() == [0, 0]


def test_row_order_does_not_matter(frame: pd.DataFrame) -> None:
    shuffled = frame.sample(frac=1, random_state=3)
    pd.testing.assert_frame_equal(
        build_features(shuffled).sort_index(), build_features(frame), check_exact=True
    )


def test_invalid_transactions_are_rejected(frame: pd.DataFrame) -> None:
    with pytest.raises(SchemaError, match="missing column 'card_id'"):
        build_features(frame.drop(columns="card_id"))
    with pytest.raises(SchemaError, match="unexpected column 'extra'"):
        build_features(frame.assign(extra=1))


def test_feature_schema_is_strict(frame: pd.DataFrame) -> None:
    features = build_features(frame)
    with pytest.raises(SchemaError, match="feature columns"):
        validate_features(features[NAMES[::-1]])
    with pytest.raises(SchemaError, match="'hour_sin' has 1 values out of bounds"):
        validate_features(
            features.assign(hour_sin=features["hour_sin"].where(features.index > 0, 2))
        )
    with pytest.raises(SchemaError, match="'amount_log' has type int64"):
        validate_features(features.assign(amount_log=1))


def test_schema_change_needs_a_new_version() -> None:
    """If this fails, increase FEATURE_SCHEMA_VERSION and update both values."""
    assert (FEATURE_SCHEMA_VERSION, schema_fingerprint()[:12]) == ("1.0.0", "ccb61b93c741")
