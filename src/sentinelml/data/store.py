"""Versioned datasets on disk, identified by a fingerprint of their content."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel

from sentinelml.data.schema import LABEL, SCHEMA_VERSION, validate
from sentinelml.data.split import Splits

Source = Literal["synthetic", "ieee-cis"]


class Manifest(BaseModel):
    dataset_id: str
    source: Source
    fingerprint: str
    schema_version: str
    rows: int
    fraud_rows: int
    first_event: datetime
    last_event: datetime
    created_at: datetime
    # How the data was produced, for example the synthetic generator settings.
    parameters: dict[str, Any]


class IntegrityError(RuntimeError):
    """The stored data does not match its manifest."""


def fingerprint(frame: pd.DataFrame) -> str:
    """Hash the content, not the file, so a new Parquet version does not change it."""
    digest = hashlib.sha256(SCHEMA_VERSION.encode())
    digest.update(frame.to_csv(index=False, lineterminator="\n").encode())
    return digest.hexdigest()


def save_dataset(
    frame: pd.DataFrame, root: Path, source: Source, parameters: dict[str, Any]
) -> Path:
    """Validate and store a dataset. Returns its directory."""
    validate(frame)
    content = fingerprint(frame)
    manifest = Manifest(
        dataset_id=f"{source}-{content[:12]}",
        source=source,
        fingerprint=content,
        schema_version=SCHEMA_VERSION,
        rows=len(frame),
        fraud_rows=int(frame[LABEL].sum()),
        first_event=frame["event_time"].min().to_pydatetime(),
        last_event=frame["event_time"].max().to_pydatetime(),
        created_at=datetime.now(UTC),
        parameters=parameters,
    )
    directory = root / manifest.dataset_id
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / "dataset.parquet", index=False)
    (directory / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    return directory


def load_manifest(directory: Path) -> Manifest:
    return Manifest.model_validate_json((directory / "manifest.json").read_text())


def load_dataset(directory: Path) -> pd.DataFrame:
    """Read a dataset, checking that it is intact and still matches the schema."""
    manifest = load_manifest(directory)
    if manifest.schema_version != SCHEMA_VERSION:
        raise IntegrityError(
            f"dataset uses schema {manifest.schema_version}, this code uses {SCHEMA_VERSION}"
        )
    frame = pd.read_parquet(directory / "dataset.parquet")
    validate(frame)
    if fingerprint(frame) != manifest.fingerprint:
        raise IntegrityError(f"{directory} does not match its recorded fingerprint")
    return frame


def save_splits(splits: Splits, directory: Path) -> dict[str, Any]:
    """Store the splits with a summary that records each one's fingerprint and period."""
    summary: dict[str, Any] = {}
    for name, part in splits.items():
        part.to_parquet(directory / f"{name}.parquet", index=False)
        summary[name] = {
            "rows": len(part),
            "fraud_rows": int(part[LABEL].sum()),
            "first_event": part["event_time"].min().isoformat(),
            "last_event": part["event_time"].max().isoformat(),
            "fingerprint": fingerprint(part),
        }
    write_json(directory / "splits.json", summary)
    return summary


def load_split(directory: Path, name: Literal["train", "validation", "test"]) -> pd.DataFrame:
    """Read one split, checking it against the recorded fingerprint."""
    summary = json.loads((directory / "splits.json").read_text())
    frame = pd.read_parquet(directory / f"{name}.parquet")
    validate(frame)
    if fingerprint(frame) != summary[name]["fingerprint"]:
        raise IntegrityError(f"the {name} split does not match its recorded fingerprint")
    return frame


def write_json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n")
