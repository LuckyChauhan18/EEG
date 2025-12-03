import os
from pathlib import Path

project_name = "src"

list_of_files = [

    # Core package structure
    f"{project_name}/__init__.py",
    f"{project_name}/main.py",

    # Data and pipeline steps
    f"{project_name}/data/__init__.py",
    f"{project_name}/data/data_loader.py",
    f"{project_name}/data/data_preprocessing.py",
    f"{project_name}/data/feature_engineering.py",

    # Machine Learning Models
    f"{project_name}/models/__init__.py",
    f"{project_name}/models/classical_ml.py",
    f"{project_name}/models/deep_models.py",
    f"{project_name}/models/hybrid_model.py",

    # Experiment and MLOps
    f"{project_name}/mlops/__init__.py",
    f"{project_name}/mlops/experiment_tracking.py",
    f"{project_name}/mlops/data_versioning.py",

    # Evaluation & Utils
    f"{project_name}/evaluation/__init__.py",
    f"{project_name}/evaluation/metrics.py",

    f"{project_name}/utils/__init__.py",
    f"{project_name}/utils/helpers.py",

    # Deployment (API + App Frontend)
    "app/__init__.py",
    "app/api.py",
    "app/ui.py",

    # Data folders
    "data/raw/.gitkeep",
    "data/processed/.gitkeep",

    # Notebooks, Reports and Models tracking
    "notebooks/.gitkeep",
    "reports/figures/.gitkeep",
    "reports/tables/.gitkeep",
    "models/.gitkeep",
    "tests/.gitkeep",

    # Project-level configuration
    "requirements.txt",
    "Dockerfile",
    ".dockerignore",
    ".gitignore",
    "README.md",
    "dvc.yaml",
    "config.yaml",
]

for filepath in list_of_files:
    filepath = Path(filepath)
    filedir, filename = os.path.split(filepath)

    if filedir != "":
        os.makedirs(filedir, exist_ok=True)

    if (not os.path.exists(filepath)) or (os.path.getsize(filepath) == 0):
        with open(filepath, "w") as f:
            pass  # create empty file
    else:
        print(f"⚠️ File already exists: {filepath}")

print("\n🎉 Project directory structure created successfully!")
