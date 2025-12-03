import os
import sys

# Make sure project root is on sys.path so "src" can be imported
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import mlflow
import mlflow.sklearn
from dagshub import dagshub_logger

from src.utils.logger import get_logger
from src.utils.config import get_config   # 👈 NEW: config loader

# NEW: for saving model to disk
import joblib  

logger = get_logger()
config = get_config()   # 👈 load config once and reuse


def setup_mlflow_dagshub():
    """
    Configure MLflow to use DagsHub as tracking server.
    Uses env vars by default, but can be extended with config if needed.
    Relies on env vars:
      - MLFLOW_TRACKING_URI
      - DAGSHUB_USER
      - DAGSHUB_TOKEN
    """
    # Default tracking URI uses DAGSHUB_USER and EEG repo if env not set
    default_user = os.getenv("DAGSHUB_USER", "DAGSHUB_USER")
    default_repo = "EEG"
    default_tracking = f"https://dagshub.com/{default_user}/{default_repo}.mlflow"

    # If you want, you can add tracking URI to config later and read like:
    # tracking_uri = config.mlflow.get("tracking_uri", default_tracking)
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", default_tracking)

    os.environ["MLFLOW_TRACKING_USERNAME"] = os.getenv("DAGSHUB_USER", "")
    os.environ["MLFLOW_TRACKING_PASSWORD"] = os.getenv("DAGSHUB_TOKEN", "")

    mlflow.set_tracking_uri(tracking_uri)
    logger.info(f"MLflow tracking URI set to: {tracking_uri}")


def load_kaggle_data():
    try:
        # 👇 Read paths from config instead of hardcoding
        kaggle_cfg = config.data.get("kaggle", {})
        data_dir = kaggle_cfg.get("base_dir", "data/raw/epileptic-seizure-recognition")
        csv_file = kaggle_cfg.get("filename", "data.csv")

        file_path = os.path.join(data_dir, csv_file)

        if not os.path.exists(file_path):
            logger.error(f"Dataset not found at {file_path}")
            raise FileNotFoundError(f"Dataset not found at {file_path}")

        df = pd.read_csv(file_path)

        # Convert 5-class → binary (1 = seizure, 0 = non-seizure)
        df["label"] = df["y"].apply(lambda x: 1 if x == 1 else 0)

        # If there is any unnamed index column, drop it safely
        if "Unnamed" in df.columns:
            df = df.drop(columns=["Unnamed"])
            logger.info("Dropped 'Unnamed' column from dataset")

        logger.info(f"Dataset loaded successfully with shape {df.shape}")
        return df

    except Exception as e:
        logger.exception(f"Error while loading dataset: {str(e)}")
        raise e


def train_baseline_model():
    try:
        # Setup MLflow to use DagsHub
        setup_mlflow_dagshub()

        df = load_kaggle_data()

        X = df.drop(columns=["y", "label"])
        y = df["label"]

        logger.info("Splitting dataset into train/test sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        logger.info("Initializing RandomForest model...")
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

        # 👇 Get experiment name from config instead of hardcoding
        experiment_name = config.mlflow.get(
            "experiment_kaggle_binary",
            "kaggle_binary_baseline"
        )
        mlflow.set_experiment(experiment_name)

        # dagshub_logger will also log metrics/params/artifacts to DagsHub
        with dagshub_logger() as dlogger, mlflow.start_run(run_name="baseline_random_forest"):
            logger.info("Training model...")
            model.fit(X_train, y_train)

            logger.info("Evaluating model...")
            y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)

            # Log parameters/metrics to MLflow (which goes to DagsHub)
            mlflow.log_param("model", "RandomForestClassifier")
            mlflow.log_param("n_estimators", 100)
            mlflow.log_param("task_type", "binary_seizure_detection")

            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("precision_weighted", report['weighted avg']["precision"])
            mlflow.log_metric("recall_weighted", report['weighted avg']["recall"])
            mlflow.log_metric("f1_weighted", report['weighted avg']["f1-score"])

            # Also log via dagshub_logger (optional, but nice)
            dlogger.log_metrics({
                "accuracy": acc,
                "precision_weighted": report['weighted avg']["precision"],
                "recall_weighted": report['weighted avg']["recall"],
                "f1_weighted": report['weighted avg']["f1-score"],
            })

            # Save model locally and log as artifact
            models_dir = os.path.join(PROJECT_ROOT, "models")
            os.makedirs(models_dir, exist_ok=True)
            model_path = os.path.join(models_dir, "baseline_random_forest.pkl")

            logger.info(f"Saving model to {model_path}")
            joblib.dump(model, model_path)

            # Log the file into the MLflow run on DagsHub
            mlflow.log_artifact(model_path, artifact_path="model")

            logger.info(f"Training complete. Accuracy: {acc:.4f}")
            print("\n------ Baseline Binary Model Results (DagsHub) ------")
            print(f"Accuracy: {acc:.4f}")
            print(classification_report(y_test, y_pred))

    except Exception as e:
        logger.exception(f"Error occurred during model training: {str(e)}")
        raise e


if __name__ == "__main__":
    train_baseline_model()
