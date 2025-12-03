import os
import sys

# Make sure project root is on sys.path so "src" can be imported
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from src.utils.logger import get_logger
from src.utils.config import get_config

logger = get_logger()
config = get_config()


def load_and_clean_kaggle():
    """
    Load Kaggle EEG dataset, convert to binary labels,
    clean unnecessary columns, and return df.
    """
    kaggle_cfg = config.data.get("kaggle", {})
    data_dir = kaggle_cfg.get("base_dir", "data/raw/epileptic-seizure-recognition")
    csv_file = kaggle_cfg.get("filename", "data.csv")

    file_path = os.path.join(data_dir, csv_file)

    if not os.path.exists(file_path):
        logger.error(f"Kaggle dataset not found at: {file_path}")
        raise FileNotFoundError(f"Kaggle dataset not found at: {file_path}")

    df = pd.read_csv(file_path)
    logger.info(f"Kaggle raw dataset loaded with shape: {df.shape}")

    if "y" not in df.columns:
        raise KeyError("Expected target column 'y' not found in Kaggle dataset")

    # 5-class → binary: 1 = seizure, others = non-seizure
    df["label"] = df["y"].apply(lambda x: 1 if x == 1 else 0)

    # Drop obvious junk columns if present
    for col in df.columns:
        if col.lower().startswith("unnamed"):
            df = df.drop(columns=[col])
            logger.info(f"Dropped junk column: {col}")

    logger.info(f"Kaggle cleaned dataset shape: {df.shape}")
    return df


def preprocess_kaggle_to_numpy(test_size: float = 0.2, random_state: int = 42):
    """
    Preprocess Kaggle dataset into scaled numpy arrays and save to disk:
      - data/processed/kaggle/X_train.npy, X_test.npy, y_train.npy, y_test.npy
      - models/kaggle_scaler.pkl
    """
    try:
        df = load_and_clean_kaggle()

        X = df.drop(columns=["y", "label"])
        y = df["label"]

        logger.info("Splitting Kaggle dataset into train/test sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        logger.info("Fitting StandardScaler on training data...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Prepare output directories
        processed_dir = os.path.join(PROJECT_ROOT, "data", "processed", "kaggle")
        models_dir = os.path.join(PROJECT_ROOT, "models")
        os.makedirs(processed_dir, exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)

        # Save numpy arrays
        import numpy as np
        np.save(os.path.join(processed_dir, "X_train.npy"), X_train_scaled)
        np.save(os.path.join(processed_dir, "X_test.npy"), X_test_scaled)
        np.save(os.path.join(processed_dir, "y_train.npy"), y_train.to_numpy())
        np.save(os.path.join(processed_dir, "y_test.npy"), y_test.to_numpy())

        # Save scaler
        scaler_path = os.path.join(models_dir, "kaggle_scaler.pkl")
        joblib.dump(scaler, scaler_path)

        logger.info("Kaggle preprocessing completed.")
        logger.info(f"Saved processed data to: {processed_dir}")
        logger.info(f"Saved scaler to: {scaler_path}")

        print("\n✅ Kaggle preprocessing done.")
        print(f"Processed data saved to: {processed_dir}")
        print(f"Scaler saved to: {scaler_path}")

    except Exception as e:
        logger.exception(f"Error during Kaggle preprocessing: {str(e)}")
        raise e


if __name__ == "__main__":
    preprocess_kaggle_to_numpy()
