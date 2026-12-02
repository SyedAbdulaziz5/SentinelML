import json
from pathlib import Path

import pandas as pd
import pytest

from sentinelml.data.analysis import explore, quality_checks
from sentinelml.data.cli import main
from sentinelml.data.schema import LABEL
from sentinelml.data.store import IntegrityError, load_dataset, load_manifest, load_split
from tests.data.conftest import CI_CONFIG

# Changes only if the generator, its CI config or the schema changes on purpose.
CI_FINGERPRINT = "a34fc9080c491c2128e661d313e224dfaed988d14ab2ec82a926798b58005c8f"


def prepare(data_dir: Path) -> Path:
    assert main(["prepare", "--config", str(CI_CONFIG), "--data-dir", str(data_dir)]) == 0
    (directory,) = (data_dir / "datasets").iterdir()
    return directory


def test_prepare_creates_verified_versioned_dataset(tmp_path: Path) -> None:
    directory = prepare(tmp_path)

    manifest = load_manifest(directory)
    assert manifest.source == "synthetic"
    assert manifest.fingerprint == CI_FINGERPRINT
    assert manifest.parameters["seed"] == 7
    assert len(load_dataset(directory)) == 5_000

    train, test = load_split(directory, "train"), load_split(directory, "test")
    assert train["event_time"].max() < test["event_time"].min()
    # Exploration must describe the training split only.
    assert json.loads((directory / "exploration.json").read_text())["rows"] == len(train)
    assert (directory / "quality.json").is_file()


def test_changed_data_is_detected(tmp_path: Path) -> None:
    directory = prepare(tmp_path)
    for name in ("dataset", "train"):
        path = directory / f"{name}.parquet"
        changed = pd.read_parquet(path)
        changed["amount"] = changed["amount"] + 1
        changed.to_parquet(path, index=False)

    with pytest.raises(IntegrityError):
        load_dataset(directory)
    with pytest.raises(IntegrityError):
        load_split(directory, "train")
    assert main(["validate", str(directory)]) == 1


def test_missing_ieee_files_give_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", "--source", "ieee-cis", "--data-dir", str(tmp_path)]) == 1
    assert "train_transaction.csv" in capsys.readouterr().err


def test_quality_checks_find_problems(frame: pd.DataFrame) -> None:
    assert {check.status for check in quality_checks(frame)} == {"pass"}

    frame[LABEL] = 0
    frame["card_network"] = "visa"
    frame.loc[: len(frame) * 2 // 3, "device_type"] = None
    frame = pd.concat([frame, frame.head(1).assign(transaction_id="copy")], ignore_index=True)
    statuses = {check.name: check.status for check in quality_checks(frame)}
    assert statuses["both_classes_present"] == "fail"
    assert statuses["constant_columns"] == "warn"
    assert statuses["mostly_missing_columns"] == "warn"
    assert statuses["repeated_transactions"] == "warn"


def test_exploration_counts_every_row(frame: pd.DataFrame) -> None:
    summary = explore(frame)
    for key in ("fraud_by_hour", "fraud_by_device_type"):
        assert sum(group["rows"] for group in summary[key].values()) == len(frame)
    assert "(missing)" in summary["fraud_by_device_type"]
