"""Preprocessing that is fitted on training data and saved for inference."""

from typing import Self

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sentinelml.features.build import build_features
from sentinelml.features.definitions import (
    CATEGORICAL,
    FEATURE_SCHEMA_VERSION,
    NUMERIC,
    schema_fingerprint,
)


class FeaturePipeline:
    """Feature building plus fitted imputation, scaling and encoding.

    `scale` helps linear models. Tree models do not need it.
    """

    def __init__(self, *, scale: bool, min_category_rows: int = 50) -> None:
        self.feature_schema_version = FEATURE_SCHEMA_VERSION
        self.feature_schema_fingerprint = schema_fingerprint()
        self.known_categories: dict[str, frozenset[str]] = {}
        numeric = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
        if scale:
            numeric.append(("scale", StandardScaler()))
        self._transformer = ColumnTransformer(
            [
                ("numeric", Pipeline(numeric), NUMERIC),
                (
                    "category",
                    # Rare and unknown values share one "infrequent" column if training had
                    # rare values. Otherwise unknown values are all zeros.
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=min_category_rows,
                        sparse_output=False,
                    ),
                    CATEGORICAL,
                ),
            ],
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")

    def fit(self, train: pd.DataFrame) -> Self:
        """Learn medians, scales and categories. Pass the training split only."""
        features = build_features(train)
        self._transformer.fit(features)
        self.known_categories = {name: frozenset(features[name]) for name in CATEGORICAL}
        return self

    def transform(self, frame: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return the model input for each row. `history` supplies earlier transactions."""
        return self.transform_features(build_features(frame, history))

    def transform_features(self, features: pd.DataFrame) -> pd.DataFrame:
        if self.feature_schema_fingerprint != schema_fingerprint():
            raise ValueError(
                f"pipeline was fitted with feature schema {self.feature_schema_version}, which "
                f"does not match this code ({FEATURE_SCHEMA_VERSION})"
            )
        result: pd.DataFrame = self._transformer.transform(features)
        return result

    def unknown_categories(self, features: pd.DataFrame) -> pd.Series:
        """Name the features in each row whose value was never seen in training.

        Callers must not ignore this: the model has no knowledge of such values.
        """
        unknown = pd.DataFrame(
            {name: ~features[name].isin(list(self.known_categories[name])) for name in CATEGORICAL}
        )
        names = [[str(n) for n, is_new in row.items() if is_new] for _, row in unknown.iterrows()]
        return pd.Series(names, index=features.index, dtype=object)
