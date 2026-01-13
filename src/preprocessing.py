# src/preprocessing.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.config import (
    TARGET_COL,
    NUMERIC_COLS,
    BINARY_COLS,
    CATEGORICAL_COLS,
    RANDOM_STATE,
    TEST_SIZE
)


def build_preprocessor():
    """
    Build sklearn ColumnTransformer for preprocessing
    """

    numeric_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    binary_pipeline = Pipeline(steps=[
        ("encoder", OneHotEncoder(drop="if_binary", sparse_output=False))
    ])

    categorical_pipeline = Pipeline(steps=[
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS),
            ("bin", binary_pipeline, BINARY_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS)
        ]
    )

    return preprocessor


def preprocess_and_split(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()

    return X_train, X_test, y_train, y_test, preprocessor
