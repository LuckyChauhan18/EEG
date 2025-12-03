import os
import sys

# Make sure project root is on sys.path so "src" can be imported
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import numpy as np
from src.utils.logger import get_logger
from src.utils.config import get_config

logger = get_logger()
config = get_config()


def load_kaggle_processed():
    """
    Load preprocessed Kaggle EEG data from .npy files:
      - X_train, X_test, y_train, y_test

    Files are expected in: config.data.kaggle.processed_dir
    """
    kaggle_cfg = config.data.get("kaggle", {})
    processed_dir = kaggle_cfg.get("processed_dir", "data/processed/kaggle")

    X_train_path = os.path.join(PROJECT_ROOT, processed_dir, "X_train.npy")
    X_test_path = os.path.join(PROJECT_ROOT, processed_dir, "X_test.npy")
    y_train_path = os.path.join(PROJECT_ROOT, processed_dir, "y_train.npy")
    y_test_path = os.path.join(PROJECT_ROOT, processed_dir, "y_test.npy")

    for p in [X_train_path, X_test_path, y_train_path, y_test_path]:
        if not os.path.exists(p):
            logger.error(f"Processed file not found: {p}")
            raise FileNotFoundError(f"Processed file not found: {p}")

    logger.info(f"Loading processed Kaggle data from: {processed_dir}")

    X_train = np.load(X_train_path)
    X_test = np.load(X_test_path)
    y_train = np.load(y_train_path)
    y_test = np.load(y_test_path)

    logger.info(
        f"Loaded processed Kaggle arrays: "
        f"X_train={X_train.shape}, X_test={X_test.shape}, "
        f"y_train={y_train.shape}, y_test={y_test.shape}"
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Simple manual test
    X_train, X_test, y_train, y_test = load_kaggle_processed()
    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test :", y_test.shape)
