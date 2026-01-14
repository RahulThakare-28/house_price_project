# src/train.py

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline

from src.data_loader import load_data
from src.preprocessing import preprocess_and_split
from src.utils import evaluate_regression
from src.config import RIDGE_ALPHA, LASSO_ALPHA


def train_and_compare_models():
    """
    Train Linear, Ridge, and Lasso regression models
    and compare their performance.
    """

    # Load data
    df = load_data()

    # Preprocessing
    X_train, X_test, y_train, y_test, preprocessor = preprocess_and_split(df)

    models = {
        "LinearRegression": LinearRegression(),
        "RidgeRegression": Ridge(alpha=RIDGE_ALPHA),
        "LassoRegression": Lasso(alpha=LASSO_ALPHA)
    }

    results = {}
    trained_models = {}

    for model_name, model in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", model)
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = evaluate_regression(y_test, y_pred)

        results[model_name] = metrics
        trained_models[model_name] = pipeline

        print(f"\n{model_name} Performance:")
        print(f"RMSE: {metrics['RMSE']:.2f}")
        print(f"R2 Score: {metrics['R2']:.4f}")

    return trained_models, results
