import numpy as np
import pandas as pd
import pytest

from sentinelml.data.schema import LABEL, SchemaError, validate


def test_valid_frame_passes_unchanged(frame: pd.DataFrame) -> None:
    before = frame.copy()
    validate(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_label_is_optional_for_unlabeled_data(frame: pd.DataFrame) -> None:
    unlabeled = frame.drop(columns=LABEL)
    validate(unlabeled, require_label=False)
    with pytest.raises(SchemaError, match="missing column 'is_fraud'"):
        validate(unlabeled)


def test_reports_every_problem(frame: pd.DataFrame) -> None:
    broken = frame.drop(columns="amount").assign(surprise=1)
    with pytest.raises(SchemaError) as error:
        validate(broken)
    assert error.value.problems == ["missing column 'amount'", "unexpected column 'surprise'"]


@pytest.mark.parametrize("value", [-1.0, 1_000_001.0, np.inf])
def test_amount_out_of_bounds(frame: pd.DataFrame, value: float) -> None:
    frame.loc[0, "amount"] = value
    with pytest.raises(SchemaError, match="'amount' has 1 values outside"):
        validate(frame)


def test_wrong_types_are_not_converted(frame: pd.DataFrame) -> None:
    frame["amount"] = frame["amount"].astype("string")
    frame["event_time"] = frame["event_time"].dt.tz_localize(None)
    with pytest.raises(SchemaError) as error:
        validate(frame)
    assert len(error.value.problems) == 2


@pytest.mark.parametrize("name", ["amount", "event_time", "card_id"])
def test_required_values_cannot_be_missing(frame: pd.DataFrame, name: str) -> None:
    frame.loc[0, name] = None
    with pytest.raises(SchemaError, match=f"'{name}' has 1 missing values"):
        validate(frame)


def test_blank_text_and_duplicate_ids(frame: pd.DataFrame) -> None:
    frame.loc[0, "product_category"] = " "
    frame.loc[[1], "transaction_id"] = frame["transaction_id"].iloc[0]
    with pytest.raises(SchemaError) as error:
        validate(frame)
    assert error.value.problems == [
        "'product_category' has 1 blank values",
        "'transaction_id' has 1 duplicate values",
    ]


def test_empty_frame_fails(frame: pd.DataFrame) -> None:
    with pytest.raises(SchemaError, match="no rows"):
        validate(frame.head(0))
