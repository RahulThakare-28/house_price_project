# main.py
import src
from src.data_loader import load_data
from src.data_cleaning import clean_data
from src.eda import (
    target_distribution,
    numerical_feature_analysis,
    categorical_feature_analysis,
    correlation_analysis
)
from src.config import NUMERIC_COLS, BINARY_COLS, CATEGORICAL_COLS


def main():
    # Load data
    df = src.data_loader.load_data()
    print(df.info())

    # Clean data
    df = clean_data(df, BINARY_COLS)

    # EDA
    target_distribution(df)
    numerical_feature_analysis(df, NUMERIC_COLS)
    categorical_feature_analysis(df, CATEGORICAL_COLS)
    correlation_analysis(df)


if __name__ == "__main__":
    main()
