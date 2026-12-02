"""Chronological train, validation and test splitting."""

from dataclasses import dataclass

import pandas as pd

from sentinelml.data.schema import LABEL


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def items(self) -> list[tuple[str, pd.DataFrame]]:
        return [("train", self.train), ("validation", self.validation), ("test", self.test)]


def chronological_split(
    frame: pd.DataFrame, *, train_share: float = 0.70, validation_share: float = 0.15
) -> Splits:
    """Train on the oldest data and test on the newest.

    Rows with the same timestamp always stay together, so shares are approximate.
    """
    if not (train_share > 0 and validation_share > 0 and train_share + validation_share < 1):
        raise ValueError("shares must be positive and leave room for a test set")

    times = frame["event_time"].sort_values(ignore_index=True)
    validation_start = times[int(len(times) * train_share)]
    test_start = times[int(len(times) * (train_share + validation_share))]

    splits = Splits(
        train=frame[frame["event_time"] < validation_start].reset_index(drop=True),
        validation=frame[
            (frame["event_time"] >= validation_start) & (frame["event_time"] < test_start)
        ].reset_index(drop=True),
        test=frame[frame["event_time"] >= test_start].reset_index(drop=True),
    )
    for name, part in splits.items():
        if part[LABEL].nunique() < 2:
            raise ValueError(f"the {name} split does not contain both classes")
    return splits
