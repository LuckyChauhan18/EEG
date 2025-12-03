import os
import yaml


class Config:
    """
    Simple YAML-based config loader.
    Usage:
        cfg = Config("config/config.yaml")
        cfg.data["kaggle"]["base_dir"]
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found at {config_path}")

        with open(config_path, "r") as f:
            self._config = yaml.safe_load(f)

        self.data = self._config.get("data", {})
        self.mlflow = self._config.get("mlflow", {})
        self.project = self._config.get("project", {})


def get_config(config_path: str = "config/config.yaml") -> Config:
    return Config(config_path)
