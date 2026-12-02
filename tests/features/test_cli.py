from pathlib import Path

from sentinelml.artifacts import load_artifact
from sentinelml.data.cli import main as data_main
from sentinelml.data.store import load_split
from sentinelml.features.cli import main
from sentinelml.features.pipeline import FeaturePipeline
from tests.conftest import CI_CONFIG


def test_fits_and_saves_from_a_dataset(tmp_path: Path) -> None:
    assert data_main(["prepare", "--config", str(CI_CONFIG), "--data-dir", str(tmp_path)]) == 0
    (dataset,) = (tmp_path / "datasets").iterdir()
    assert main([str(dataset), "--scale", "--artifact-dir", str(tmp_path)]) == 0

    (directory,) = (tmp_path / "features").iterdir()
    pipeline, metadata = load_artifact(directory, FeaturePipeline)
    assert metadata.details["fitted_rows"] == len(load_split(dataset, "train"))
    output = pipeline.transform(load_split(dataset, "validation"))
    assert list(output.columns) == metadata.details["output_columns"]


def test_missing_dataset_gives_a_clean_error(tmp_path: Path) -> None:
    assert main([str(tmp_path), "--artifact-dir", str(tmp_path)]) == 1
