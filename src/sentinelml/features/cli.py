"""Command line for feature engineering."""

import argparse
import sys
from pathlib import Path

from sentinelml.artifacts import save_artifact
from sentinelml.config import StorageSettings
from sentinelml.data.store import IntegrityError, load_manifest, load_split
from sentinelml.features.definitions import FEATURE_SCHEMA_VERSION, schema_fingerprint
from sentinelml.features.pipeline import FeaturePipeline


def fit(dataset: Path, artifact_dir: Path, *, scale: bool) -> Path:
    """Fit preprocessing on the training split of a dataset and save it."""
    manifest = load_manifest(dataset)
    train = load_split(dataset, "train")
    pipeline = FeaturePipeline(scale=scale).fit(train)
    columns = list(pipeline.transform(train.head(1)).columns)
    variant = "scaled" if scale else "unscaled"
    directory = artifact_dir / "features" / f"{manifest.dataset_id}-{variant}"
    save_artifact(
        pipeline,
        directory,
        {
            "kind": "feature-pipeline",
            "source": manifest.source,
            "dataset_fingerprint": manifest.fingerprint,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_schema_fingerprint": schema_fingerprint(),
            "scaled": scale,
            "fitted_rows": len(train),
            "output_columns": columns,
        },
    )
    print(f"fitted on {len(train)} training rows: {len(columns)} model inputs, {directory}")
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sentinelml-features", description=__doc__)
    parser.add_argument("dataset", type=Path, help="dataset folder made by sentinelml-data")
    parser.add_argument("--scale", action="store_true", help="scale numbers, for linear models")
    parser.add_argument("--artifact-dir", type=Path, default=StorageSettings().artifact_dir)
    args = parser.parse_args(argv)
    try:
        fit(args.dataset, args.artifact_dir, scale=args.scale)
    except (IntegrityError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
