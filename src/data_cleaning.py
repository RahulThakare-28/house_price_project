# src/data_cleaning.py

import pandas as pd


def check_missing_values(df: pd.DataFrame) -> None:
    print("\nMissing Values:")
    print(df.isnull().sum())


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    print(f"\nRemoved {before - after} duplicate rows")
    return df


def validate_binary_columns(df: pd.DataFrame, binary_cols: list) -> None:
    print("\nBinary Column Validation:")
    for col in binary_cols:
        print(f"{col}: {df[col].unique()}")


def clean_data(df: pd.DataFrame, binary_cols: list) -> pd.DataFrame:
    """
    Perform basic cleaning and validation
    """
    check_missing_values(df)
    df = remove_duplicates(df)
    validate_binary_columns(df, binary_cols)

    return df
