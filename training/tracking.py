import os
import mlflow
import subprocess

from pathlib import Path


def setup_mlflow():

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5002"
    )

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment("SpamGuard")


def get_git_commit():

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True
    ).strip()


def get_dataset_version():

    content = Path(
        "data/processed.dvc"
    ).read_text()

    for line in content.splitlines():

        if "md5:" in line:

            return line.split("md5:", 1)[1].strip()

    raise ValueError("Dataset hash not found.")