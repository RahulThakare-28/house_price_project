
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

BEST_MODEL_NAME = "best_model.joblib"

DATA_PATH = "data/housing.csv"

TARGET_COL = "price"

NUMERIC_COLS = [
    "area", "bedrooms", "bathrooms", "stories", "parking"
]

BINARY_COLS = [
    "mainroad", "guestroom", "basement",
    "hotwaterheating", "airconditioning", "prefarea"
]

CATEGORICAL_COLS = [
    "furnishingstatus"
]

# ---------------- SETTINGS ----------------
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Ridge & Lasso hyperparameters
RIDGE_ALPHA = 1.0
LASSO_ALPHA = 0.1