"""Command line for the data pipeline. Each step can run on its own."""

import argparse
import sys
from pathlib import Path

from sentinelml.config import StorageSettings
from sentinelml.data import ieee_cis, synthetic
from sentinelml.data.analysis import explore, quality_checks
from sentinelml.data.schema import SchemaError
from sentinelml.data.split import chronological_split
from sentinelml.data.store import (
    IntegrityError,
    load_dataset,
    load_manifest,
    load_split,
    save_dataset,
    save_splits,
    write_json,
)


def ingest(args: argparse.Namespace) -> Path:
    if args.source == "synthetic":
        config = synthetic.load_config(args.config)
        frame, parameters = synthetic.generate(config), config.model_dump(mode="json")
    else:
        raw_dir = args.raw_dir or args.data_dir / "raw" / "ieee-cis"
        frame, parameters = ieee_cis.load(raw_dir), {}
    directory = save_dataset(frame, args.data_dir / "datasets", args.source, parameters)
    manifest = load_manifest(directory)
    print(f"ingested {manifest.rows} rows ({manifest.fraud_rows} fraud) to {directory}")
    return directory


def run_validate(directory: Path) -> None:
    load_dataset(directory)
    print("schema and fingerprint: pass")


def run_quality(directory: Path) -> None:
    checks = quality_checks(load_dataset(directory))
    write_json(directory / "quality.json", [check.model_dump() for check in checks])
    for check in checks:
        print(f"quality {check.status}: {check.name} ({check.detail})")
    if any(check.status == "fail" for check in checks):
        raise ValueError("data quality checks failed")


def run_split(directory: Path) -> None:
    for name, part in save_splits(chronological_split(load_dataset(directory)), directory).items():
        print(f"split {name}: {part['rows']} rows, {part['fraud_rows']} fraud")


def run_explore(directory: Path) -> None:
    write_json(directory / "exploration.json", explore(load_split(directory, "train")))
    print(f"explored the training split: {directory / 'exploration.json'}")


STEPS = {
    "validate": (run_validate, "check the schema and fingerprint"),
    "quality": (run_quality, "run data quality checks"),
    "split": (run_split, "split by time into train, validation and test"),
    "explore": (run_explore, "summarize the training split"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sentinelml-data", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("ingest", "create a dataset"), ("prepare", "ingest, then run every step")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--source", choices=["synthetic", "ieee-cis"], default="synthetic")
        command.add_argument("--config", type=Path, default=Path("configs/synthetic.toml"))
        command.add_argument("--raw-dir", type=Path, help="folder with the IEEE-CIS CSV files")
        command.add_argument("--data-dir", type=Path, default=StorageSettings().data_dir)
    for name, (_, text) in STEPS.items():
        commands.add_parser(name, help=text).add_argument("dataset", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command in STEPS:
            STEPS[args.command][0](args.dataset)
        else:
            directory = ingest(args)
            if args.command == "prepare":
                for step, _ in STEPS.values():
                    step(directory)
    except (SchemaError, IntegrityError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
