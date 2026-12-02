from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinelml.artifacts import ArtifactError, load_artifact, save_artifact
from sentinelml.data.split import chronological_split
from sentinelml.features.build import build_features
from sentinelml.features.pipeline import FeaturePipeline


@pytest.fixture
def fitted(frame: pd.DataFrame) -> FeaturePipeline:
    return FeaturePipeline(scale=True).fit(chronological_split(frame).train)


def test_fitted_values_come_from_training_data(
    fitted: FeaturePipeline, frame: pd.DataFrame
) -> None:
    splits = chronological_split(frame)
    train = fitted.transform(splits.train)
    assert train["amount_log"].mean() == pytest.approx(0, abs=1e-9)
    assert train["amount_log"].std(ddof=0) == pytest.approx(1)

    # Scoring very different data must not refit anything.
    extreme = splits.test.assign(amount=splits.test["amount"] * 100)
    assert fitted.transform(extreme)["amount_log"].mean() > 1
    pd.testing.assert_frame_equal(fitted.transform(splits.train), train)


def test_output_is_complete_and_stable(fitted: FeaturePipeline, frame: pd.DataFrame) -> None:
    splits = chronological_split(frame)
    output = fitted.transform(splits.validation, history=splits.train)
    assert np.isfinite(output.to_numpy()).all()
    assert list(output.columns) == list(fitted.transform(splits.test.head(1)).columns)


def test_unknown_category_is_scored_and_reported(
    fitted: FeaturePipeline, frame: pd.DataFrame
) -> None:
    rows = frame.tail(2).copy()
    rows["product_category"] = pd.array(["crypto_vouchers", "groceries"], dtype="string")
    features = build_features(rows)
    assert fitted.unknown_categories(features).tolist() == [["product_category"], []]
    assert np.isfinite(fitted.transform_features(features).to_numpy()).all()


def test_changed_feature_schema_is_rejected(fitted: FeaturePipeline, frame: pd.DataFrame) -> None:
    fitted.feature_schema_fingerprint = "old"
    with pytest.raises(ValueError, match="does not match this code"):
        fitted.transform(frame)


def test_saved_pipeline_gives_identical_output(
    fitted: FeaturePipeline, frame: pd.DataFrame, tmp_path: Path
) -> None:
    save_artifact(fitted, tmp_path, {"kind": "features"})
    loaded, metadata = load_artifact(tmp_path, FeaturePipeline)
    assert metadata.details == {"kind": "features"}
    pd.testing.assert_frame_equal(
        loaded.transform(frame), fitted.transform(frame), check_exact=True
    )


def test_unsafe_artifacts_are_rejected(fitted: FeaturePipeline, tmp_path: Path) -> None:
    metadata = save_artifact(fitted, tmp_path, {})
    with pytest.raises(ArtifactError, match="expected str"):
        load_artifact(tmp_path, str)

    old = metadata.model_copy(update={"libraries": {"scikit-learn": "0.1"}})
    (tmp_path / "metadata.json").write_text(old.model_dump_json())
    with pytest.raises(ArtifactError, match="saved with"):
        load_artifact(tmp_path, FeaturePipeline)

    with (tmp_path / "artifact.joblib").open("ab") as file:
        file.write(b"x")
    with pytest.raises(ArtifactError, match="checksum"):
        load_artifact(tmp_path, FeaturePipeline)
