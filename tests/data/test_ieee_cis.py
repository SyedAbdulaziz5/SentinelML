"""Uses tiny handmade files in the Kaggle layout, not real IEEE-CIS data."""

from pathlib import Path

import pandas as pd
import pytest

from sentinelml.data.ieee_cis import load
from sentinelml.data.schema import validate

TRANSACTIONS = """\
TransactionID,isFraud,TransactionDT,TransactionAmt,ProductCD,card1,card4,card6,addr1,P_emaildomain,V1
12,1,90000,50.5,C,200,,debit,,,1.0
11,0,86400,68.5,W,100,visa,credit,315.0,mail.example,
"""
IDENTITY = "TransactionID,id_01,DeviceType\n12,0.0,mobile\n"


def test_maps_files_to_schema(tmp_path: Path) -> None:
    (tmp_path / "train_transaction.csv").write_text(TRANSACTIONS)
    (tmp_path / "train_identity.csv").write_text(IDENTITY)

    frame = load(tmp_path)

    validate(frame)
    assert frame["transaction_id"].tolist() == ["11", "12"]
    assert frame.loc[0, "billing_region"] == "315"
    assert frame.loc[0, "card_id"] == "100"
    assert frame["device_type"].isna().tolist() == [True, False]
    assert frame.loc[1, "device_type"] == "mobile"
    assert frame["billing_region"].isna().tolist() == [False, True]
    assert frame["event_time"].diff().iloc[1] == pd.Timedelta(seconds=3600)


def test_missing_files_explain_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"docs/data-pipeline\.md"):
        load(tmp_path)
