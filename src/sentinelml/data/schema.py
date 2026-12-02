"""The canonical transaction schema that every data source is mapped to."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0.0"
LABEL = "is_fraud"

Kind = Literal["string", "float", "timestamp", "label"]

_DTYPES: dict[Kind, str] = {
    "string": "string",
    "float": "float64",
    "timestamp": "datetime64[us, UTC]",
    "label": "int8",
}


@dataclass(frozen=True)
class Column:
    name: str
    kind: Kind
    nullable: bool = False
    minimum: float | None = None
    maximum: float | None = None


COLUMNS: tuple[Column, ...] = (
    Column("transaction_id", "string"),
    Column("event_time", "timestamp"),
    Column("amount", "float", minimum=0.0, maximum=1_000_000.0),
    Column("product_category", "string"),
    Column("card_id", "string"),
    Column("card_network", "string", nullable=True),
    Column("card_type", "string", nullable=True),
    Column("billing_region", "string", nullable=True),
    Column("email_domain", "string", nullable=True),
    Column("device_type", "string", nullable=True),
    Column(LABEL, "label", minimum=0, maximum=1),
)


class SchemaError(ValueError):
    """Raised with every problem found, not only the first one."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Schema validation failed: " + "; ".join(problems))


def expected_columns(*, require_label: bool = True) -> list[Column]:
    return [column for column in COLUMNS if require_label or column.name != LABEL]


def to_canonical(frame: pd.DataFrame) -> pd.DataFrame:
    """Order columns, set storage types and sort by time.

    For use by data sources on values they have already parsed. It is not a way to
    repair bad input: call `validate` on the result.
    """
    typed = frame[[column.name for column in COLUMNS]].astype(
        {column.name: _DTYPES[column.kind] for column in COLUMNS}
    )
    return typed.sort_values(["event_time", "transaction_id"], ignore_index=True)


def validate(frame: pd.DataFrame, *, require_label: bool = True) -> None:
    """Raise SchemaError unless the frame matches the schema. Never changes the data."""
    columns = expected_columns(require_label=require_label)
    names = [column.name for column in columns]
    problems = [f"missing column '{name}'" for name in names if name not in frame]
    problems += [f"unexpected column '{name}'" for name in frame.columns if name not in names]
    if frame.empty:
        problems.append("dataset has no rows")

    for column in columns:
        if column.name in frame:
            problems += _column_problems(frame[column.name], column)

    if "transaction_id" in frame and (
        duplicates := int(frame["transaction_id"].duplicated().sum())
    ):
        problems.append(f"'transaction_id' has {duplicates} duplicate values")
    if problems:
        raise SchemaError(problems)


def _column_problems(values: pd.Series, column: Column) -> list[str]:
    expected = _DTYPES[column.kind]
    if str(values.dtype) != expected:
        return [f"'{column.name}' has type {values.dtype}, expected {expected}"]

    problems = []
    missing = int(values.isna().sum())
    if missing and not column.nullable:
        problems.append(f"'{column.name}' has {missing} missing values")

    present = values.dropna()
    if column.kind == "string":
        if blank := int((present.str.strip() == "").sum()):
            problems.append(f"'{column.name}' has {blank} blank values")
    elif column.kind in ("float", "label"):
        numbers = present.to_numpy(dtype="float64")
        outside = ~np.isfinite(numbers)
        if column.minimum is not None:
            outside |= numbers < column.minimum
        if column.maximum is not None:
            outside |= numbers > column.maximum
        if count := int(outside.sum()):
            problems.append(
                f"'{column.name}' has {count} values outside [{column.minimum}, {column.maximum}]"
            )
    return problems
