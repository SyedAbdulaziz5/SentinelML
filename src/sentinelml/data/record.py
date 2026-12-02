"""One incoming transaction, checked strictly before it reaches the features."""

from datetime import UTC, datetime
from typing import Annotated

import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, field_validator

from sentinelml.data.schema import COLUMNS, LABEL, to_canonical

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]

_AMOUNT = next(column for column in COLUMNS if column.name == "amount")


class TransactionRecord(BaseModel):
    """Optional fields may be null but must be sent, so a typo is never read as missing."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    transaction_id: Text
    event_time: AwareDatetime
    amount: float = Field(ge=_AMOUNT.minimum, le=_AMOUNT.maximum, allow_inf_nan=False)
    product_category: Text
    card_id: Text
    card_network: Text | None
    card_type: Text | None
    billing_region: Text | None
    email_domain: Text | None
    device_type: Text | None

    @field_validator("event_time")
    @classmethod
    def check_period(cls, value: datetime) -> datetime:
        if not 2000 <= value.astimezone(UTC).year < 2100:
            raise ValueError("event_time must be between 2000 and 2099")
        return value


def to_frame(records: list[TransactionRecord]) -> pd.DataFrame:
    """Convert records to the canonical, unlabeled form, keeping their order."""
    frame = pd.DataFrame([record.model_dump() for record in records])
    frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True)
    typed = to_canonical(frame.assign(**{LABEL: 0})).drop(columns=LABEL)
    order = [record.transaction_id for record in records]
    return typed.set_index("transaction_id", drop=False).loc[order].reset_index(drop=True)
