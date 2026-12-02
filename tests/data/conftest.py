from pathlib import Path

import pandas as pd
import pytest

from sentinelml.data.synthetic import SyntheticConfig, generate, load_config

CI_CONFIG = Path(__file__).parents[2] / "configs" / "ci.toml"


@pytest.fixture(scope="session")
def ci_config() -> SyntheticConfig:
    return load_config(CI_CONFIG)


@pytest.fixture(scope="session")
def ci_source(ci_config: SyntheticConfig) -> pd.DataFrame:
    return generate(ci_config)


@pytest.fixture
def frame(ci_source: pd.DataFrame) -> pd.DataFrame:
    """A copy that a test may change."""
    return ci_source.copy()
