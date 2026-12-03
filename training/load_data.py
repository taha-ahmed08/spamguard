import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed")


def load_datasets():

    train = pd.read_csv(
        DATA_PATH / "train.csv",
        keep_default_na=False
    )

    validation = pd.read_csv(
        DATA_PATH / "validation.csv",
        keep_default_na=False
    )

    test = pd.read_csv(
        DATA_PATH / "test.csv",
        keep_default_na=False
    )

    return train, validation, test