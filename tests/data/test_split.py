import pandas as pd
import pytest

from sentinelml.data.schema import LABEL
from sentinelml.data.split import chronological_split


def test_splits_are_ordered_in_time_and_complete(frame: pd.DataFrame) -> None:
    shuffled = frame.sample(frac=1, random_state=1)
    splits = chronological_split(shuffled)

    assert splits.train["event_time"].max() < splits.validation["event_time"].min()
    assert splits.validation["event_time"].max() < splits.test["event_time"].min()
    ids = pd.concat([part["transaction_id"] for _, part in splits.items()])
    assert sorted(ids) == sorted(frame["transaction_id"])
    assert len(splits.train) / len(frame) == pytest.approx(0.70, abs=0.01)


def test_equal_timestamps_stay_together(frame: pd.DataFrame) -> None:
    frame["event_time"] = frame["event_time"].dt.floor("D")
    splits = chronological_split(frame)
    assert splits.train["event_time"].max() < splits.validation["event_time"].min()
    assert splits.validation["event_time"].max() < splits.test["event_time"].min()


def test_split_without_fraud_fails(frame: pd.DataFrame) -> None:
    frame.loc[frame.index[-2000:], LABEL] = 0
    with pytest.raises(ValueError, match="both classes"):
        chronological_split(frame)


def test_invalid_shares_fail(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="test set"):
        chronological_split(frame, train_share=0.9, validation_share=0.1)
