from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"

SEED = 371
MAX_LENGTH = 128
NUM_LABELS = 4

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
LABEL_TO_ID = {name: idx for idx, name in enumerate(LABEL_NAMES)}
ID_TO_LABEL = {idx: name for idx, name in enumerate(LABEL_NAMES)}

TRAIN_PER_CLASS = 5000
VAL_PER_CLASS = 500
TEST_PER_CLASS = 500

TRAIN_SIZE = TRAIN_PER_CLASS * NUM_LABELS
VAL_SIZE = VAL_PER_CLASS * NUM_LABELS
TEST_SIZE = TEST_PER_CLASS * NUM_LABELS
