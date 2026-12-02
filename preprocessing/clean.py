import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/SMSSpamCollection")


def load_data():
    df = pd.read_csv(
        RAW_PATH,
        sep="\t",
        names=["label", "message"],
        keep_default_na=False
    )

    return df


def clean_data(df):
    df = df.copy()

    df = df.dropna()

    df["message"] = df["message"].str.strip()
    df["label"] = df["label"].str.strip().str.lower()

    df = df[df["message"] != ""]

    # Identify duplicate messages
    df["message_key"] = (
        df["message"]
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )

    # Remove messages with conflicting labels
    label_counts = df.groupby("message_key")["label"].nunique()

    conflicting = label_counts[label_counts > 1].index

    df = df[~df["message_key"].isin(conflicting)]

    # Remove duplicate messages
    df = df.drop_duplicates(subset=["message_key"])

    df = df.drop(columns=["message_key"])

    return df.reset_index(drop=True)