"""Saving and loading fitted objects with integrity and version checks.

joblib files can run code when loaded. The checksum detects corruption or a swapped
file, but not an attacker who can also change the metadata. Only load artifacts from
storage you control.
"""

import hashlib
import io
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
from pydantic import BaseModel

# Libraries whose version must match between saving and loading.
PINNED_LIBRARIES = ("scikit-learn", "numpy", "pandas")


class ArtifactError(RuntimeError):
    """The artifact is damaged or was made by incompatible software."""


class ArtifactMetadata(BaseModel):
    sha256: str
    created_at: datetime
    libraries: dict[str, str]
    details: dict[str, Any]


def _libraries() -> dict[str, str]:
    return {name: version(name) for name in PINNED_LIBRARIES}


def save_artifact(value: object, directory: Path, details: dict[str, Any]) -> ArtifactMetadata:
    directory.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    joblib.dump(value, buffer)
    content = buffer.getvalue()
    metadata = ArtifactMetadata(
        sha256=hashlib.sha256(content).hexdigest(),
        created_at=datetime.now(UTC),
        libraries=_libraries(),
        details=details,
    )
    (directory / "artifact.joblib").write_bytes(content)
    (directory / "metadata.json").write_text(metadata.model_dump_json(indent=2) + "\n")
    return metadata


def load_artifact[T](directory: Path, expected: type[T]) -> tuple[T, ArtifactMetadata]:
    """Check the file before unpickling it, then check the type of what it holds."""
    metadata = ArtifactMetadata.model_validate_json((directory / "metadata.json").read_text())
    content = (directory / "artifact.joblib").read_bytes()
    if hashlib.sha256(content).hexdigest() != metadata.sha256:
        raise ArtifactError(f"{directory} does not match its recorded checksum")
    if metadata.libraries != _libraries():
        raise ArtifactError(f"saved with {metadata.libraries}, but this has {_libraries()}")
    value = joblib.load(io.BytesIO(content))
    if not isinstance(value, expected):
        raise ArtifactError(f"expected {expected.__name__}, found {type(value).__name__}")
    return value, metadata
