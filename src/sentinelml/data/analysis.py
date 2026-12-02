"""Data quality checks and exploratory analysis."""

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel

from sentinelml.data.schema import LABEL

Status = Literal["pass", "warn", "fail"]


class Check(BaseModel):
    name: str
    status: Status
    detail: str


def quality_checks(frame: pd.DataFrame) -> list[Check]:
    """Check a schema-valid dataset for problems that would undermine training."""
    fraud = int(frame[LABEL].sum())
    rate = fraud / len(frame)
    content = [name for name in frame.columns if name != "transaction_id"]
    repeated = int(frame.duplicated(subset=content).sum())
    constant = [name for name in content if frame[name].nunique(dropna=False) < 2]
    sparse = {name: share for name, share in missing_share(frame).items() if share > 0.5}
    zero = int((frame["amount"] == 0).sum())
    days = frame["event_time"].dt.floor("D")
    empty_days = (days.max() - days.min()).days + 1 - days.nunique()

    return [
        Check(
            name="both_classes_present",
            status="pass" if 0 < fraud < len(frame) else "fail",
            detail=f"{fraud} fraud rows out of {len(frame)}",
        ),
        Check(
            name="fraud_is_minority",
            status="pass" if rate < 0.2 else "warn",
            detail=f"fraud rate {rate:.4f}",
        ),
        Check(
            name="repeated_transactions",
            status="warn" if repeated else "pass",
            detail=f"{repeated} rows repeat another row apart from the ID",
        ),
        Check(
            name="constant_columns",
            status="warn" if constant else "pass",
            detail=", ".join(constant) or "none",
        ),
        Check(
            name="mostly_missing_columns",
            status="warn" if sparse else "pass",
            detail=", ".join(f"{name} {share:.1%}" for name, share in sparse.items()) or "none",
        ),
        Check(
            name="zero_amounts",
            status="warn" if zero else "pass",
            detail=f"{zero} rows with amount 0",
        ),
        Check(
            name="days_without_transactions",
            status="warn" if empty_days else "pass",
            detail=f"{empty_days} days",
        ),
    ]


def missing_share(frame: pd.DataFrame) -> dict[str, float]:
    return {str(name): float(share) for name, share in frame.isna().mean().items()}


def explore(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize a dataset. Run it on the training split, so choices never see test data."""
    quantiles = [0.01, 0.25, 0.5, 0.75, 0.95, 0.99]
    amounts = {
        name: {
            "mean": float(values.mean()),
            **{f"p{q * 100:.0f}": float(values.quantile(q)) for q in quantiles},
            "max": float(values.max()),
        }
        for name, values in (
            ("legitimate", frame.loc[frame[LABEL] == 0, "amount"]),
            ("fraud", frame.loc[frame[LABEL] == 1, "amount"]),
        )
        if len(values)
    }
    return {
        "rows": len(frame),
        "fraud_rate": float(frame[LABEL].mean()),
        "first_event": frame["event_time"].min().isoformat(),
        "last_event": frame["event_time"].max().isoformat(),
        "missing_share": missing_share(frame),
        "amount": amounts,
        "fraud_by_hour": _fraud_by(frame, frame["event_time"].dt.hour),
        **{
            f"fraud_by_{name}": _fraud_by(frame, frame[name])
            for name in ("product_category", "card_network", "card_type", "device_type")
        },
    }


def _fraud_by(frame: pd.DataFrame, key: pd.Series) -> dict[str, dict[str, float]]:
    groups = frame[LABEL].groupby(key.astype("string").fillna("(missing)")).agg(["size", "mean"])
    return {
        str(name): {"rows": int(size), "fraud_rate": float(mean)}
        for name, size, mean in groups.itertuples()
    }
