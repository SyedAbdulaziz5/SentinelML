"""Loader for the IEEE-CIS Fraud Detection dataset from Kaggle.

Only columns that a live request could reasonably supply are used. The many
anonymized columns (V, C, D, M and id_*) have no known meaning, so a real request
could not provide them. See docs/decisions/0002-canonical-schema.md.
"""

from pathlib import Path

import pandas as pd

from sentinelml.data.schema import LABEL, to_canonical

TRANSACTION_FILE = "train_transaction.csv"
IDENTITY_FILE = "train_identity.csv"

# TransactionDT is a number of seconds from an undisclosed moment. This date is an
# arbitrary anchor, so calendar dates and absolute clock hours are NOT real.
# Order, gaps and daily cycles are preserved.
ARBITRARY_START = pd.Timestamp("2017-12-01", tz="UTC")

_TRANSACTION_COLUMNS = {
    "TransactionID": "transaction_id",
    "TransactionDT": "event_time",
    "TransactionAmt": "amount",
    "ProductCD": "product_category",
    "card1": "card_id",
    "card4": "card_network",
    "card6": "card_type",
    "addr1": "billing_region",
    "P_emaildomain": "email_domain",
    "isFraud": LABEL,
}
_IDENTITY_COLUMNS = {"TransactionID": "transaction_id", "DeviceType": "device_type"}


def load(raw_dir: Path) -> pd.DataFrame:
    """Read the Kaggle training files and map them to the canonical schema.

    The Kaggle test files have no labels, so they are not used.
    """
    missing = [n for n in (TRANSACTION_FILE, IDENTITY_FILE) if not (raw_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{', '.join(missing)} not found in {raw_dir}. See docs/data-pipeline.md for how to "
            "get the IEEE-CIS files, or use the synthetic source."
        )

    transactions = pd.read_csv(
        raw_dir / TRANSACTION_FILE,
        usecols=list(_TRANSACTION_COLUMNS),
        dtype={"TransactionID": "Int64", "card1": "Int64", "addr1": "Int64"},
    ).rename(columns=_TRANSACTION_COLUMNS)
    identity = pd.read_csv(
        raw_dir / IDENTITY_FILE, usecols=list(_IDENTITY_COLUMNS), dtype={"TransactionID": "Int64"}
    ).rename(columns=_IDENTITY_COLUMNS)

    # Most transactions have no identity record, so device_type is often missing.
    frame = transactions.merge(identity, on="transaction_id", how="left", validate="one_to_one")
    frame["event_time"] = ARBITRARY_START + pd.to_timedelta(frame["event_time"], unit="s")
    return to_canonical(frame)
