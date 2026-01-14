

import os
import joblib

from src.config import MODEL_DIR, BEST_MODEL_NAME


def select_best_model(trained_models: dict, results: dict, metric="R2"):

    #Select the best model based on evaluation metric


    best_model_name = max(results, key=lambda x: results[x][metric])
    best_model = trained_models[best_model_name]
    best_score = results[best_model_name][metric]

    print("\nBest Model Selected:")
    print(f"Model: {best_model_name}")
    print(f"{metric}: {best_score:.4f}")

    return best_model_name, best_model


def save_model(model, model_name=BEST_MODEL_NAME):

    #Save trained model using joblib


    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, model_name)

    joblib.dump(model, model_path)

    print(f"\n Model saved at: {model_path}")

    return model_path
