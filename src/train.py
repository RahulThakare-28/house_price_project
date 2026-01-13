# src/train.py

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from src.preprocessing import preprocess_and_split
from src.data_loader import load_data


def train_model():
    df = load_data()

    X_train, X_test, y_train, y_test, preprocessor = preprocess_and_split(df)

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    model.fit(X_train, y_train)

    return model
