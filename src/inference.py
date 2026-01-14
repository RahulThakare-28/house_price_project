
import joblib
import pandas as pd
import os

from src.config import MODEL_DIR, BEST_MODEL_NAME


def load_model():
    """
    Load trained model pipeline
    """
    model_path = os.path.join(MODEL_DIR, BEST_MODEL_NAME)

    if not os.path.exists(model_path):
        raise FileNotFoundError(" Trained model not found. Train the model first.")

    model = joblib.load(model_path)
    return model


def predict_price(input_data: dict):
    model = load_model()

    input_df = pd.DataFrame([input_data])

    # normalize categorical columns safely
    for col in input_df.columns:
        if input_df[col].dtype == "object":
            input_df[col] = (
                input_df[col]
                .astype(str)
                .str.lower()
                .str.strip()
            )

    prediction = model.predict(input_df)
    return prediction[0]
