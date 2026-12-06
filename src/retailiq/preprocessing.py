"""Reusable scikit-learn preprocessing pipeline (fit once, persist with joblib, reuse at inference)."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C


def build_preprocessor() -> ColumnTransformer:
    skewed = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False)),
    ])
    return ColumnTransformer(
        [("skewed", skewed, C.SKEWED), ("numeric", numeric, C.NUMERIC),
         ("categorical", categorical, C.CATEGORICAL), ("binary", "passthrough", C.BINARY)],
        verbose_feature_names_out=False,
    )
