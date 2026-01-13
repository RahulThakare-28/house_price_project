# src/eda.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import TARGET_COL


def target_distribution(df: pd.DataFrame):
    plt.figure(figsize=(6,4))
    sns.histplot(df[TARGET_COL], kde=True)
    plt.title("Price Distribution")
    plt.show()


def numerical_feature_analysis(df: pd.DataFrame, num_cols: list):
    for col in num_cols:
        plt.figure(figsize=(5,4))
        sns.scatterplot(x=df[col], y=df[TARGET_COL])
        plt.title(f"{col} vs Price")
        plt.show()


def categorical_feature_analysis(df: pd.DataFrame, cat_cols: list):
    for col in cat_cols:
        plt.figure(figsize=(5,4))
        sns.boxplot(x=df[col], y=df[TARGET_COL])
        plt.title(f"{col} vs Price")
        plt.show()


def correlation_analysis(df: pd.DataFrame):
    plt.figure(figsize=(10,7))
    sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
    plt.title("Correlation Heatmap")
    plt.show()
