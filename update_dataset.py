import pandas as pd

from pathlib import Path

from preprocessing.clean import clean_data
from preprocessing.validate import validate_data


def message_keys(df):

    return (
        df["message"]
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )


def main():

    train_path = Path("data/processed/train.csv")

    train = pd.read_csv(
        train_path,
        keep_default_na=False
    )

    validation = pd.read_csv(
        "data/processed/validation.csv",
        keep_default_na=False
    )

    test = pd.read_csv(
        "data/processed/test.csv",
        keep_default_na=False
    )

    new_data = pd.read_csv(
        "data/raw/new_messages.csv",
        keep_default_na=False
    )

    print("Current training records:", len(train))
    print("Incoming records:", len(new_data))

    new_data = clean_data(new_data)

    validate_data(new_data)

    reserved_keys = set(message_keys(validation))
    reserved_keys.update(message_keys(test))

    new_data = new_data[
        ~message_keys(new_data).isin(reserved_keys)
    ]

    combined = pd.concat(
        [train, new_data],
        ignore_index=True
    )

    combined = clean_data(combined)

    validate_data(combined)

    combined.to_csv(train_path, index=False)

    print("Updated training records:", len(combined))
    print("Net records added:", len(combined) - len(train))

    print("Validation records unchanged:", len(validation))
    print("Test records unchanged:", len(test))

    print("\nDataset V2 preparation completed!")


if __name__ == "__main__":
    main()