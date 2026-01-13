# src/config.py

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