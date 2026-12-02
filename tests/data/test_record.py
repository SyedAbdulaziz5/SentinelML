import json
from typing import Any

import pytest
from pydantic import ValidationError

from sentinelml.data.record import TransactionRecord, to_frame
from sentinelml.data.schema import validate

VALID: dict[str, Any] = {
    "transaction_id": "t-1",
    "event_time": "2025-03-01T02:30:00+05:00",
    "amount": 950,
    "product_category": "electronics",
    "card_id": "card-1",
    "card_network": "visa",
    "card_type": None,
    "billing_region": "region-01",
    "email_domain": "mail.example",
    "device_type": "mobile",
}


def parse(**changes: Any) -> TransactionRecord:
    return TransactionRecord.model_validate_json(json.dumps(VALID | changes))


def test_valid_records_become_a_valid_frame_in_order() -> None:
    frame = to_frame([parse(transaction_id="b"), parse(transaction_id="a")])
    validate(frame, require_label=False)
    assert frame["transaction_id"].tolist() == ["b", "a"]
    assert frame["event_time"].iloc[0].isoformat() == "2025-02-28T21:30:00+00:00"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("amount", "950"),
        ("amount", True),
        ("amount", -1),
        ("amount", 1_000_001),
        ("amount", None),
        ("event_time", "yesterday"),
        ("event_time", "2025-03-01T02:30:00"),
        ("event_time", "1970-01-01T00:00:00Z"),
        ("event_time", "2025-02-30T00:00:00Z"),
        ("product_category", " "),
        ("card_id", 12),
        ("surprise", "x"),
    ],
)
def test_bad_values_are_rejected(field: str, value: Any) -> None:
    with pytest.raises(ValidationError, match=field):
        parse(**{field: value})


@pytest.mark.parametrize("field", list(VALID))
def test_every_field_must_be_sent(field: str) -> None:
    content = {name: value for name, value in VALID.items() if name != field}
    with pytest.raises(ValidationError, match=field):
        TransactionRecord.model_validate_json(json.dumps(content))
