import os
import sys

# Ensure project root path is present
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import mlflow
from dagshub import dagshub_logger
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from src.utils.logger import get_logger
from src.utils.config import get_config
from src.data.data_loader import load_kaggle_processed

logger = get_logger()
config = get_config()


def setup_mlflow_dagshub():
    """ Attach MLflow to DagsHub with fallback env values. """

    default_user = os.getenv("DAGSHUB_USER", "DAGSHUB_USER")
    default_repo = "EEG"
    default_tracking = f"https://dagshub.com/{default_user}/{default_repo}.mlflow"

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", default_tracking)

    os.environ["MLFLOW_TRACKING_USERNAME"] = os.getenv("DAGSHUB_USER", "")
    os.environ["MLFLOW_TRACKING_PASSWORD"] = os.getenv("DAGSHUB_TOKEN", "")

    mlflow.set_tracking_uri(tracking_uri)
    logger.info(f"MLflow tracking URI set to: {tracking_uri}")


def train_using_processed_data():

    setup_mlflow_dagshub()

    logger.info("Loading processed Kaggle dataset...")
    X_train, X_test, y_train, y_test = load_kaggle_processed()

    logger.info("Initializing model...")
    model = RandomForestClassifier(
        n_estimators=150,   # slight change to differentiate from baseline
        random_state=42,
        n_jobs=-1
    )

    experiment_name = config.mlflow.get("experiment_kaggle_binary", "kaggle_binary_baseline")
    mlflow.set_experiment(experiment_name)

    with dagshub_logger() as dlogger, mlflow.start_run(run_name="processed_data_rf"):
        
        logger.info("Training model on processed dataset...")
        model.fit(X_train, y_train)

        logger.info("Evaluating model...")
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)

        # Logging metadata
        mlflow.log_param("model", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 150)
        mlflow.log_param("data_version", "processed_numpy_v1")

        # Logging metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision_weighted", report['weighted avg']["precision"])
        mlflow.log_metric("recall_weighted", report['weighted avg']["recall"])
        mlflow.log_metric("f1_weighted", report['weighted avg']["f1-score"])

        dlogger.log_metrics({
            "accuracy": acc,
            "precision_weighted": report['weighted avg']["precision"],
            "recall_weighted": report['weighted avg']["recall"],
            "f1_weighted": report['weighted avg']["f1-score"],
        })

        # Save model
        models_dir = os.path.join(PROJECT_ROOT, "models")
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, "processed_rf.pkl")

        logger.info(f"Saving trained model to {model_path}...")
        joblib.dump(model, model_path)

        mlflow.log_artifact(model_path, artifact_path="processed-model")

        print("\n🎯 Processed Training Completed!")
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    train_using_processed_data()
