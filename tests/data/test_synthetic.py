import pandas as pd
import pytest
from pydantic import ValidationError

from sentinelml.data.schema import LABEL, validate
from sentinelml.data.store import fingerprint
from sentinelml.data.synthetic import DriftScenario, FraudPatterns, SyntheticConfig, generate


def test_output_matches_schema_and_fraud_rate(
    frame: pd.DataFrame, ci_config: SyntheticConfig
) -> None:
    validate(frame)
    assert len(frame) == ci_config.rows
    assert frame[LABEL].sum() == round(ci_config.rows * ci_config.fraud_rate)
    assert frame["event_time"].is_monotonic_increasing


def test_same_seed_gives_same_data(ci_source: pd.DataFrame, ci_config: SyntheticConfig) -> None:
    assert fingerprint(generate(ci_config)) == fingerprint(ci_source)
    other = generate(ci_config.model_copy(update={"seed": ci_config.seed + 1}))
    assert fingerprint(other) != fingerprint(ci_source)


def test_amount_alone_does_not_separate_fraud(frame: pd.DataFrame) -> None:
    """Rank AUC of amount: 0.5 is no signal, 0 or 1 is perfect separation."""
    ranks = frame["amount"].rank()
    fraud = frame[LABEL] == 1
    positives, negatives = fraud.sum(), (~fraud).sum()
    auc = (ranks[fraud].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    assert 0.2 < auc < 0.8


def test_no_category_value_is_only_fraud(frame: pd.DataFrame) -> None:
    for name in ("product_category", "billing_region", "email_domain", "device_type"):
        assert frame.groupby(name)[LABEL].mean().max() < 0.6


def _later_and_earlier(config: SyntheticConfig, scenario: DriftScenario) -> list[pd.DataFrame]:
    drifted = generate(config.model_copy(update={"drift": scenario}))
    validate(drifted)
    start = pd.Timestamp(config.start) + pd.Timedelta(days=int(config.days * config.drift_start))
    return [drifted[drifted["event_time"] >= start], drifted[drifted["event_time"] < start]]


def test_drift_scenarios_change_only_later_data(ci_config: SyntheticConfig) -> None:
    later, earlier = _later_and_earlier(ci_config, DriftScenario.HIGH_VALUE_SURGE)
    assert later["amount"].mean() > 2 * earlier["amount"].mean()

    later, earlier = _later_and_earlier(ci_config, DriftScenario.SHIFTED_HOURS)
    assert (
        (later["event_time"].dt.hour < 6).mean() > 0.4 > (earlier["event_time"].dt.hour < 6).mean()
    )

    later, earlier = _later_and_earlier(ci_config, DriftScenario.DEVICE_CHANGE)
    assert (later["device_type"] == "tablet").mean() > 0.5
    assert not (earlier["device_type"] == "tablet").any()

    later, earlier = _later_and_earlier(ci_config, DriftScenario.UNFAMILIAR_CATEGORIES)
    assert set(later["product_category"]) - set(earlier["product_category"]) == {
        "crypto_vouchers",
        "event_tickets",
    }


def test_invalid_settings_fail() -> None:
    with pytest.raises(ValidationError, match="add up to 1"):
        FraudPatterns(takeover=0.9)
    with pytest.raises(ValidationError, match="fraud_rte"):
        SyntheticConfig.model_validate({"fraud_rte": 0.1})
