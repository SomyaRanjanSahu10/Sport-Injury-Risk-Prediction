from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sports_injury.features import add_engineered_features


@dataclass(frozen=True)
class DatasetSplit:
    X: pd.DataFrame
    y: pd.Series
    numeric_features: list[str]
    categorical_features: list[str]


def prepare_features(df: pd.DataFrame, target: str, id_column: str = "player_id") -> DatasetSplit:
    if target not in df.columns:
        raise ValueError(f"Target column not found: {target}")
    enriched = add_engineered_features(df)
    drop_columns = {target, id_column}
    X = enriched.drop(columns=[column for column in drop_columns if column in enriched.columns])
    y = enriched[target].astype(int)
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    if not numeric:
        raise ValueError("No numeric features available for modelling")
    return DatasetSplit(X=X, y=y, numeric_features=numeric, categorical_features=categorical)


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )
